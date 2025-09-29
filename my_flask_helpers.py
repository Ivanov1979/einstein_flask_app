from flask import Flask, render_template, request
import sympy as sp

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    result = ""
    if request.method == "POST":
        coord_system = request.form.get("coord_system")
        radius = float(request.form.get("radius", 1))
        Lambda_val = float(request.form.get("Lambda", 0))

        # Define coordinates based on selection
        if coord_system == "polar":
            r, theta = sp.symbols('r theta', real=True)
            x_expr = r*sp.cos(theta)
            y_expr = r*sp.sin(theta)
            z_expr = 0
            coords = [r, theta]
        elif coord_system == "cartesian":
            x, y, z = sp.symbols('x y z', real=True)
            x_expr, y_expr, z_expr = x, y, z
            coords = [x, y, z]
        else:
            result = "Other coordinate systems not yet implemented."
            return render_template("index.html", result=result)

        # Compute differentials
        diff_symbols = [sp.Symbol(f'd{c}') for c in coords]
        dx = sum([sp.diff(x_expr, c)*ds for c, ds in zip(coords, diff_symbols)])
        dy = sum([sp.diff(y_expr, c)*ds for c, ds in zip(coords, diff_symbols)])
        dz = sum([sp.diff(z_expr, c)*ds for c, ds in zip(coords, diff_symbols)])
        ds2 = sp.expand(dx**2 + dy**2 + dz**2)

        # Metric tensor
        g = sp.zeros(len(coords))
        for i, ci in enumerate(diff_symbols):
            for j, cj in enumerate(diff_symbols):
                g[i,j] = sp.collect(ds2, ci*cj).coeff(ci*cj)

        # Simplified Einstein tensor for demonstration
        g_inv = g.inv()
        Ricci = sp.zeros(len(coords))  # placeholder
        R_scalar = 0
        G_tensor = Ricci - sp.Rational(1,2)*R_scalar*g
        G_total = G_tensor + Lambda_val*g

        result = f"Metric tensor g_mu_nu:\n{g}\n\nEinstein tensor + Lambda term:\n{G_total}"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
