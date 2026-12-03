import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.animation import FuncAnimation

def animate_sheet(
    z_data,
    time,
    filename,
    aspect_ratio
    ):
    fig, ax = plt.subplots()

    n_frames = len(z_data)

    sheet_line, = ax.plot(
        np.real(z_data[0]),
        np.imag(z_data[0]),
        'k-'
    )
    
    xmin = min(np.min(np.real(z)) for z in z_data)
    xmax = max(np.max(np.real(z)) for z in z_data)
    ymin = min(np.min(np.imag(z)) for z in z_data)
    ymax = max(np.max(np.imag(z)) for z in z_data)

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect(aspect_ratio)

    title = ax.set_title(f"t={time[0]:.2f}")

    def update(frame):
        # Each frame may contain a different number of markers.
        sheet_line.set_xdata(np.real(z_data[frame]))
        sheet_line.set_ydata(np.imag(z_data[frame]))

        title.set_text(f"t={time[frame]:.2f}")

        return sheet_line, title

    desired_time = 10  # seconds
    fps_desired = n_frames / desired_time
    interval_desired = desired_time * 1000 / n_frames

    print(f"framerate = {fps_desired} fps")

    sheet_animation = animation.FuncAnimation(
        fig,
        update,
        frames=n_frames,
        interval=interval_desired,
        blit=False
    )

    sheet_animation.save(filename, writer='ffmpeg', fps=fps_desired)

# NOTE the below code is AI-generated...
def plot_side_by_side(
    frames,
    times,
    dash_indices=None,
    x_scale=1.0,
    y_scale=1.0,
    panel_origin=0.0,
    panel_width=1.0,
    colors="black",
    xlabel="",
    ylabel="",
    time_unit="",
    time_scale=1.0,
    equal_aspect=False,
    top_axis=False,
    zero_line=False,
    ylim=None,
    title=None,
    figsize=None,
    save_path=None,
):
    number_frames = len(frames)

    if dash_indices is None:
        dash_indices = [[] for f in range(number_frames)]

    if isinstance(colors, str):
        colors = [colors] * number_frames

    fig, axes = plt.subplots(
        1,
        number_frames,
        sharey=True,
        squeeze=False,
        figsize=figsize,
    )
    axes = axes[0]

    # Make neighboring panels touch.
    fig.subplots_adjust(wspace=0)

    for f in range(number_frames):
        ax = axes[f]
        frame = np.asarray(frames[f])
        color = colors[f]

        x = frame.real / x_scale
        y = frame.imag / y_scale

        # Plot each segment with its requested line style.
        number_segments = len(frame) - 1

        segment_start = 0

        while segment_start < number_segments:
            is_dashed = segment_start in dash_indices[f]
            segment_end = segment_start + 1

            # Extend the group while the line style stays the same.
            while segment_end < number_segments:
                next_is_dashed = segment_end in dash_indices[f]

                if next_is_dashed != is_dashed:
                    break

                segment_end += 1

            if is_dashed:
                line_style = "--"
            else:
                line_style = "-"

            # Include the endpoint of the last segment.
            ax.plot(
                x[segment_start:segment_end + 1],
                y[segment_start:segment_end + 1],
                color=color,
                linestyle=line_style,
            )

            segment_start = segment_end

        ax.set_xlim(panel_origin, panel_origin + panel_width)

        displayed_time = times[f] * time_scale
        time_label = f"$t = {displayed_time:g}$ {time_unit}"

        # Use the title area for each panel's time label.
        ax.set_title(time_label, color=color)

        if zero_line:
            ax.axhline(0, color="black", linestyle="--")

        ax.tick_params(
            direction="in",
            top=True,
            left=(f == 0),
            right=(f == number_frames - 1),
            labelleft=(f == 0),
        )

        # Keep only one spine at each internal boundary.
        if f > 0:
            ax.spines["left"].set_visible(False)

        if top_axis:
            ax.tick_params(
                axis="x",
                labeltop=True,
                labelbottom=False,
            )

        if equal_aspect:
            ax.set_aspect("equal", adjustable="box")

    if ylim is not None:
        axes[0].set_ylim(ylim)

    axes[0].set_ylabel(ylabel)

    if top_axis:
        fig.text(0.5, 1.0, xlabel, ha="center", va="bottom")
    else:
        fig.supxlabel(xlabel)

    if title is not None:
        fig.suptitle(title)

    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight")

    return fig, axes



def animate_strength_contributions(
    frames,
    times,
    gamma0=1.0,
    filename=None,
    interval=100,
):
    fig, ax = plt.subplots()

    curves = [
        ("sheet_strength", "Total strength", "black", "-"),
        ("sheet_str_accel", "Acceleration", "#0072B2", "-"),
        ("sheet_str_advect", "Nonlinear Advection", "#E69F00", "--"),
        ("sheet_str_stretch", "Stretching Contribution", "#009E73", "-."),
    ]

    lines = []

    for attribute, label, color, style in curves:
        line, = ax.plot(
            [],
            [],
            label=label,
            color=color,
            linestyle=style,
        )

        lines.append(line)

    # Fixed limits prevent the axes from jumping between frames.
    xmin = min(np.min(frame.alpha) for frame in frames)
    xmax = max(np.max(frame.alpha) for frame in frames)

    ymin = 0.0
    ymax = 0.0

    for frame in frames:
        for attribute, label, color, style in curves:
            values = getattr(frame, attribute) / gamma0
            ymin = min(ymin, np.min(values))
            ymax = max(ymax, np.max(values))

    padding = 0.05 * (ymax - ymin)

    if padding == 0:
        padding = 0.05

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin - padding, ymax + padding)

    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$\gamma/\gamma_0$")
    ax.axhline(0, color="gray", linestyle=":")
    ax.legend()

    time_label = ax.set_title("")

    def update(f):
        frame = frames[f]

        for line, curve in zip(lines, curves):
            attribute = curve[0]

            line.set_data(
                frame.alpha,
                getattr(frame, attribute) / gamma0,
            )

        time_label.set_text(f"$t/T = {times[f]:g}$")

        return lines + [time_label]

    animation = FuncAnimation(
        fig,
        update,
        frames=len(frames),
        interval=interval,
        blit=False,
    )

    if filename is not None:
        animation.save(filename)

    return fig, animation

def animate_strength_contributions_bulk(
    frames,
    times,
    gamma0=1.0,
    filename=None,
    interval=100,
):
    fig, ax = plt.subplots()

    curves = [
        ("total", "Total strength", "black", "-"),
        ("baroclinic", "Baroclinic Terms", "#0072B2", "-"),
        ("stretching", "Stretching Contribution", "#009E73", "-."),
    ]

    def get_strength(frame, name):
        if name == "total":
            return frame.sheet_strength

        if name == "baroclinic":
            return frame.sheet_str_accel + frame.sheet_str_advect

        return frame.sheet_str_stretch

    lines = []

    for name, label, color, style in curves:
        line, = ax.plot(
            [],
            [],
            label=label,
            color=color,
            linestyle=style,
        )

        lines.append(line)

    # Fixed limits prevent the axes from jumping between frames.
    xmin = min(np.min(frame.alpha) for frame in frames)
    xmax = max(np.max(frame.alpha) for frame in frames)

    ymin = 0.0
    ymax = 0.0

    for frame in frames:
        for name, label, color, style in curves:
            values = get_strength(frame, name) / gamma0

            ymin = min(ymin, np.min(values))
            ymax = max(ymax, np.max(values))

    padding = 0.05 * (ymax - ymin)

    if padding == 0:
        padding = 0.05

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin - padding, ymax + padding)

    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$\gamma/\gamma_0$")
    ax.axhline(0, color="gray", linestyle=":")
    ax.legend()

    time_label = ax.set_title("")

    def update(f):
        frame = frames[f]

        for line, curve in zip(lines, curves):
            name = curve[0]
            strength = get_strength(frame, name)

            line.set_data(
                frame.alpha,
                strength / gamma0,
            )

        time_label.set_text(f"$t/T = {times[f]:g}$")

        return lines + [time_label]

    animation = FuncAnimation(
        fig,
        update,
        frames=len(frames),
        interval=interval,
        blit=False,
    )

    if filename is not None:
        animation.save(filename)

    return fig, animation



def plot_curves(
    x_curves,
    y_curves,
    labels,
    xlabel="",
    ylabel="",
    title="",
    ):
    fig, ax = plt.subplots()

    for i in range(len(y_curves)):
        ax.plot(
            x_curves[i],
            y_curves[i],
            label=labels[i],
        )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()

    return fig, ax

