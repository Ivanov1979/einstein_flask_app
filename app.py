from flask import Flask, render_template, request
import sympy as sp

app = Flask(__name__)

# Safe float conversion
def safe_float(value, default=1):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default

@app.route("/", methods=["GET", "POST"])
def index():
    result = ""
    if request.method == "POST":
        coord_system = request.form.get("coord_system")
        radius = safe_float(request.form.get("radius"), 1)
        Lambda_val = safe_float(request.form.get("Lambda"), 0)

        # Define coordinates and expressions
        if coord_system == "cartesian":
            x, y, z = sp.symbols("x y z", real=True)
            coords = [x, y, z]
            x_expr, y_expr, z_expr = x, y, z
        elif coord_system == "polar":
            r, theta = sp.symbols("r theta", real=True)
            coords = [r, theta]
            x_expr = r*sp.cos(theta)
            y_expr = r*sp.sin(theta)
            z_expr = 0
        elif coord_system == "cylindrical":
            r, phi, z = sp.symbols("r phi z", real=True)
            coords = [r, phi, z]
            x_expr = r*sp.cos(phi)
            y_expr = r*sp.sin(phi)
            z_expr = z
        elif coord_system == "spherical":
            r, theta, phi = sp.symbols("r theta phi", real=True)
            coords = [r, theta, phi]
            x_expr = r*sp.sin(theta)*sp.cos(phi)
            y_expr = r*sp.sin(theta)*sp.sin(phi)
            z_expr = r*sp.cos(theta)
        else:
            result = "Invalid coordinate system."
            return render_template("index.html", result=result)

        # Compute differentials
        diff_symbols = [sp.Symbol(f"d{c}") for c in coords]
        dx = sum([sp.diff(x_expr, c)*ds for c, ds in zip(coords, diff_symbols)])
        dy = sum([sp.diff(y_expr, c)*ds for c, ds in zip(coords, diff_symbols)])
        dz = sum([sp.diff(z_expr, c)*ds for c, ds in zip(coords, diff_symbols)])
        ds2 = sp.expand(dx**2 + dy**2 + dz**2)

        # Metric tensor
        g = sp.zeros(len(coords))
        for i, ci in enumerate(diff_symbols):
            for j, cj in enumerate(diff_symbols):
                g[i,j] = sp.collect(ds2, ci*cj).coeff(ci*cj)

        # Inverse metric
        g_inv = g.inv()

        # Compute Christoffel symbols
        n = len(coords)
        Gamma = sp.MutableDenseNDimArray.zeros(n, n, n)
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    s = 0
                    for m in range(n):
                        s += sp.Rational(1,2) * g_inv[k,m] * (sp.diff(g[m,j], coords[i]) + sp.diff(g[i,m], coords[j]) - sp.diff(g[i,j], coords[m]))
                    Gamma[k,i,j] = s

        # Compute Riemann tensor
        Riemann = sp.MutableDenseNDimArray.zeros(n,n,n,n)
        for l in range(n):
            for i in range(n):
                for j in range(n):
                    for k in range(n):
                        Riemann[l,i,j,k] = sp.diff(Gamma[l,i,k], coords[j]) - sp.diff(Gamma[l,i,j], coords[k])
                        for m in range(n):
                            Riemann[l,i,j,k] += Gamma[l,j,m]*Gamma[m,i,k] - Gamma[l,k,m]*Gamma[m,i,j]

        # Compute Ricci tensor
        Ricci = sp.zeros(n)
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    Ricci[i,j] += Riemann[k,i,k,j]

        # Ricci scalar
        R_scalar = sum([g_inv[i,j]*Ricci[i,j] for i in range(n) for j in range(n)])

        # Einstein tensor
        G_tensor = Ricci - sp.Rational(1,2)*R_scalar*g
        G_total = G_tensor + Lambda_val*g

        # Build result string
        result = f"Metric tensor g_mu_nu:\n{g}\n\nChristoffel symbols Γ^k_ij:\n{Gamma}\n\nRiemann tensor R^l_ijk:\n{Riemann}\n\nRicci tensor R_ij:\n{Ricci}\n\nRicci scalar R:\n{R_scalar}\n\nEinstein tensor + Lambda term:\n{G_total}"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)


