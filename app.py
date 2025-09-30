from flask import Flask, render_template, request
import sympy as sp

app = Flask(__name__)

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/compute", methods=["POST"])
def compute():
    try:
        # User inputs
        r_val = float(request.form['r'])
        theta_val = float(request.form['theta'])
        phi_val = float(request.form['phi'])
        M_val = float(request.form['M'])

        # Define symbols
        t, r, theta, phi = sp.symbols('t r theta phi')
        coords = [t, r, theta, phi]

        # Schwarzschild metric
        g = sp.Matrix([
            [-(1 - 2*M/r), 0, 0, 0],
            [0, 1/(1 - 2*M/r), 0, 0],
            [0, 0, r**2, 0],
            [0, 0, 0, r**2 * sp.sin(theta)**2]
        ])
        g_inv = g.inv()

        n = 4
        # Christoffel symbols
        Gamma = [[[0 for k in range(n)] for j in range(n)] for i in range(n)]
        for l in range(n):
            for i in range(n):
                for j in range(n):
                    sum_terms = 0
                    for k in range(n):
                        sum_terms += g_inv[l,k] * (
                            sp.diff(g[k,i], coords[j]) +
                            sp.diff(g[k,j], coords[i]) -
                            sp.diff(g[i,j], coords[k])
                        )/2
                    Gamma[l][i][j] = sp.simplify(sum_terms)

        # Riemann tensor
        Riemann = [[[[0 for d in range(n)] for c in range(n)] for b in range(n)] for a in range(n)]
        for a in range(n):
            for b in range(n):
                for c in range(n):
                    for d in range(n):
                        Riemann[a][b][c][d] = sp.diff(Gamma[a][b][d], coords[c]) - sp.diff(Gamma[a][b][c], coords[d])
                        for e in range(n):
                            Riemann[a][b][c][d] += Gamma[a][c][e]*Gamma[e][b][d] - Gamma[a][d][e]*Gamma[e][b][c]
                        Riemann[a][b][c][d] = sp.simplify(Riemann[a][b][c][d])

        # Ricci tensor
        Ricci = [[0 for j in range(n)] for i in range(n)]
        for i in range(n):
            for j in range(n):
                Ricci[i][j] = sum(Riemann[k][i][k][j] for k in range(n))
                Ricci[i][j] = sp.simplify(Ricci[i][j])

        # Ricci scalar
        Ricci_scalar = sum(g_inv[i,j]*Ricci[i][j] for i in range(n) for j in range(n))
        Ricci_scalar = sp.simplify(Ricci_scalar)

        # Einstein tensor: G_ij = R_ij - 1/2 g_ij R
        G = [[sp.simplify(Ricci[i][j] - 0.5*g[i,j]*Ricci_scalar) for j in range(n)] for i in range(n)]

        result = f"Christoffel symbols (Γ^i_jk): Computed\n"
        result += f"Riemann tensor: Computed\n"
        result += f"Ricci tensor: Computed\n"
        result += f"Ricci scalar: {Ricci_scalar}\n"
        result += f"Einstein tensor (G_ij): Computed\n"

    except Exception as e:
        result = f"Error: {e}"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)



