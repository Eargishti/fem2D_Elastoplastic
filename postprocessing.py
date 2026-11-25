import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["savefig.directory"] = "/home/edgar/Pictures/ECI212Bproj"


def read_solution(filename):
    """
    Read a FEM solution file of the form:
    

        L = 500
        H = 1000
        Nx = 101
        Ny = 201
        ux0 uy0
        ux1 uy1
        ...

    Node numbering is assumed row-major:

        node = j*Nx + i
    """

    with open(filename, "r") as f:
        L = float(f.readline().split("=")[1])
        H = float(f.readline().split("=")[1])
        Nx = int(f.readline().split("=")[1])
        Ny = int(f.readline().split("=")[1])

        data = np.loadtxt(f)

    expected_nodes = Nx * Ny

    if data.shape[0] != expected_nodes:
        raise ValueError(
            f"{filename}: expected {expected_nodes} nodes, "
            f"but found {data.shape[0]}"
        )

    ux = data[:, 0]
    uy = data[:, 1]

    # ---------------------------------------------------------
    # Undeformed nodal coordinates
    #
    # Row-major:
    #
    # node = j*Nx + i
    # ---------------------------------------------------------

    x_values = np.linspace(0.0, L, Nx)
    y_values = np.linspace(0.0, H, Ny)

    X, Y = np.meshgrid(x_values, y_values)

    # Convert displacement arrays into Ny x Nx form.
    Ux = ux.reshape((Ny, Nx))
    Uy = uy.reshape((Ny, Nx))

    return {
        "L": L,
        "H": H,
        "Nx": Nx,
        "Ny": Ny,
        "X": X,
        "Y": Y,
        "Ux": Ux,
        "Uy": Uy,
    }

def plot_deformation(filename, scale=1.0):
    """
    Create undeformed and deformed mesh figures for simultaneous viewing.

    Both plots use the same axis limits and aspect ratio so displacements
    can be compared directly. Call plt.show() after creating all figures.
    """

    sol = read_solution(filename)

    X = sol["X"]
    Y = sol["Y"]

    Ux = sol["Ux"]
    Uy = sol["Uy"]

    Nx = sol["Nx"]
    Ny = sol["Ny"]

    Xd = X + scale * Ux
    Yd = Y + scale * Uy

    # =========================================================
    # Compute ONE bounding box for both states
    # =========================================================

    xmin = min(
        np.min(X),
        np.min(Xd)
    )

    xmax = max(
        np.max(X),
        np.max(Xd)
    )

    ymin = min(
        np.min(Y),
        np.min(Yd)
    )

    ymax = max(
        np.max(Y),
        np.max(Yd)
    )

    dx = xmax - xmin
    dy = ymax - ymin

    xpad = 0.05 * dx if dx > 0 else 1.0
    ypad = 0.05 * dy if dy > 0 else 1.0

    fixed_xlim = (
        xmin - xpad,
        xmax + xpad
    )

    fixed_ylim = (
        ymin - ypad,
        ymax + ypad
    )

    # =========================================================
    # Create both configurations with identical axes.
    # =========================================================

    configurations = (
        ("Undeformed Mesh", X, Y),
        (f"Deformed Mesh — Scale = {scale:g}", Xd, Yd),
    )

    for title, mesh_x, mesh_y in configurations:
        fig, ax = plt.subplots(figsize=(8, 8))

        for j in range(Ny):
            ax.plot(mesh_x[j, :], mesh_y[j, :], color="tab:blue", linewidth=0.7)

        for i in range(Nx):
            ax.plot(mesh_x[:, i], mesh_y[:, i], color="tab:blue", linewidth=0.7)

        ax.set_xlim(*fixed_xlim)
        ax.set_ylim(*fixed_ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x", fontsize=17)
        ax.set_ylabel("y", fontsize=17)
        ax.set_title(title, fontsize=19)
        ax.tick_params(axis="both", labelsize=13)
        ax.grid(True)
        fig.tight_layout()




def plot_relative_error(
    analytical_file,
    numerical_file,
    epsilon=1.0e-14,
):
    """
    Plot relative displacement error as a function of x.

    At every x-column, calculate the L2 error over all nodes
    in the y direction:

              || U_num - U_exact ||_y
        err = ------------------------
                  || U_exact ||_y

    where both ux and uy are included.

    This gives one relative error value for each x position.
    """

    analytical = read_solution(analytical_file)
    numerical = read_solution(numerical_file)

    # =========================================================
    # Verify compatible meshes
    # =========================================================

    if (
        analytical["Nx"] != numerical["Nx"]
        or analytical["Ny"] != numerical["Ny"]
    ):
        raise ValueError(
            "Analytical and numerical solutions "
            "use different mesh dimensions."
        )

    if not np.isclose(
        analytical["L"],
        numerical["L"]
    ):
        raise ValueError(
            "Analytical and numerical solutions "
            "have different L values."
        )

    Nx = analytical["Nx"]

    L = analytical["L"]

    Ua_x = analytical["Ux"]
    Ua_y = analytical["Uy"]

    Un_x = numerical["Ux"]
    Un_y = numerical["Uy"]

    x_values = np.linspace(
        0.0,
        L,
        Nx
    )

    relative_error = np.zeros(Nx)

    # =========================================================
    # One error value per x-column
    # =========================================================

    for i in range(Nx):

        dux = (
            Un_x[:, i]
            -
            Ua_x[:, i]
        )

        duy = (
            Un_y[:, i]
            -
            Ua_y[:, i]
        )

        numerator = np.sqrt(
            np.sum(
                dux**2
                +
                duy**2
            )
        )

        denominator = np.sqrt(
            np.sum(
                Ua_x[:, i]**2
                +
                Ua_y[:, i]**2
            )
        )

        relative_error[i] = (
            numerator
            /
            max(
                denominator,
                epsilon
            )
        )

    # =========================================================
    # Plot
    # =========================================================

    plt.figure(figsize=(9, 5))

    plt.plot(
        x_values,
        relative_error,
        marker="o",
        markersize=3,
    )

    plt.xlabel("x", fontsize=17)
    plt.ylabel("Relative displacement error", fontsize=17)

    plt.title(
        "Numerical vs Analytical Solution",
        fontsize=18,
    )

    plt.xticks(fontsize=15)
    plt.yticks(fontsize=14)
    plt.gca().yaxis.get_offset_text().set_fontsize(14)

    plt.grid(True)

    plt.tight_layout()

if __name__ == "__main__":

    # Example usage

    plot_deformation(
        "Numerical.dat",
        scale=1.0
    )

    plot_relative_error(
        "Analytical.dat",
        "Numerical.dat"
    )

    # Display all figures together and keep them open until the user closes them.
    plt.show(block=True)
