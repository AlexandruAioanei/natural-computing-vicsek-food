import argparse
import csv
import json
import os
from dataclasses import dataclass, replace, asdict

import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


@dataclass
class Config:
    seed: int = 123
    L: float = 32.0
    N: int = 180
    steps: int = 800

    speed: float = 0.5
    interaction_radius: float = 3.0
    cluster_radius: float = 3.0

    noise: float = 0.05
    w_align: float = 1.0
    w_food: float = 3.0

    use_food: bool = True
    food_positions: tuple = ((8.0, 16.0), (24.0, 16.0))
    eat_radius: float = 0.6
    dynamic_food: bool = False
    respawn_delay: int = 80

    use_hunger: bool = False
    hunger_increase: float = 0.002
    hunger_reset_value: float = 0.0
    initial_hunger: float = 1.0
    max_hunger: float = 1.0

    clustered_initialisation: bool = True


def periodic_delta(a, b, L):
    return (b - a + L / 2) % L - L / 2


def initialise(cfg, rng):
    if cfg.clustered_initialisation:
        center = np.array([cfg.L / 2, cfg.L / 2])
        pos = (center + rng.normal(scale=1.0, size=(cfg.N, 2))) % cfg.L
    else:
        pos = rng.uniform(0, cfg.L, size=(cfg.N, 2))

    theta = rng.uniform(-np.pi, np.pi, size=cfg.N)
    hunger = np.full(cfg.N, cfg.initial_hunger)
    return pos, theta, hunger


def polarization(theta):
    return float(np.abs(np.mean(np.exp(1j * theta))))


def cluster_labels(pos, cfg):
    tree = cKDTree(pos, boxsize=[cfg.L, cfg.L])
    dist = tree.sparse_distance_matrix(
        tree,
        max_distance=cfg.cluster_radius,
        output_type="coo_matrix",
    )

    graph = sparse.coo_matrix(
        (np.ones_like(dist.data), (dist.row, dist.col)),
        shape=(cfg.N, cfg.N),
    )

    n_clusters, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels, minlength=n_clusters)
    return n_clusters, labels, sizes


def cluster_metrics(pos, cfg):
    n_clusters, labels, sizes = cluster_labels(pos, cfg)

    return {
        "num_clusters": int(n_clusters),
        "avg_cluster_size": float(np.mean(sizes)),
        "largest_cluster_size": int(np.max(sizes)),
    }


def nearest_active_food(pos, food_positions, food_active, cfg):
    active_food = food_positions[food_active]

    if len(active_food) == 0:
        return None, None, None

    tree_food = cKDTree(active_food, boxsize=[cfg.L, cfg.L])
    d_food, local_idx = tree_food.query(pos, k=1)

    nearest_pos = active_food[local_idx]
    delta = periodic_delta(pos, nearest_pos, cfg.L)
    norms = np.linalg.norm(delta, axis=1)
    unit_food = delta / (norms[:, None] + 1e-12)

    global_idx = np.flatnonzero(food_active)[local_idx]

    return d_food, unit_food, global_idx


def run_single(cfg):
    rng = np.random.default_rng(cfg.seed)
    pos, theta, hunger = initialise(cfg, rng)

    food_positions = np.array(cfg.food_positions, dtype=float)
    food_active = np.ones(len(food_positions), dtype=bool)
    food_timers = np.zeros(len(food_positions), dtype=int)

    first_food_time = None
    total_food_events = 0
    total_agents_reached_food = 0

    history = {
        "polarization": [],
        "num_clusters": [],
        "avg_cluster_size": [],
        "largest_cluster_size": [],
        "food_events": [],
        "agents_reached_food": [],
        "mean_hunger": [],
        "hunger_reduction": [],
    }

    regrouping_times = []
    currently_fragmented = False
    fragmentation_start = None

    for t in range(cfg.steps):
        tree = cKDTree(pos, boxsize=[cfg.L, cfg.L])
        dist = tree.sparse_distance_matrix(
            tree,
            max_distance=cfg.interaction_radius,
            output_type="coo_matrix",
        )

        neighbour_heading = np.exp(1j * theta[dist.col])
        align_matrix = sparse.coo_matrix(
            (neighbour_heading, (dist.row, dist.col)),
            shape=(cfg.N, cfg.N),
        )
        align_sum = np.asarray(align_matrix.tocsr().sum(axis=1)).ravel()

        total_vector = cfg.w_align * align_sum

        food_events_this_step = 0
        agents_reached_this_step = 0
        hunger_reduction_this_step = 0.0

        if cfg.use_food:
            d_food, unit_food, nearest_food_idx = nearest_active_food(
                pos, food_positions, food_active, cfg
            )

            if d_food is not None:
                food_vector = unit_food[:, 0] + 1j * unit_food[:, 1]

                if cfg.use_hunger:
                    food_weight = cfg.w_food * hunger
                else:
                    food_weight = cfg.w_food

                total_vector += food_weight * food_vector

                agents_at_food = d_food < cfg.eat_radius

                if np.any(agents_at_food):
                    reached_food_sources = np.unique(nearest_food_idx[agents_at_food])
                    food_events_this_step = len(reached_food_sources)
                    agents_reached_this_step = int(np.sum(agents_at_food))

                    if first_food_time is None:
                        first_food_time = t

                    if cfg.use_hunger:
                        hunger_reduction_this_step = float(
                            np.sum(hunger[agents_at_food] - cfg.hunger_reset_value)
                        )
                        hunger[agents_at_food] = cfg.hunger_reset_value

                    if cfg.dynamic_food:
                        food_active[reached_food_sources] = False
                        food_timers[reached_food_sources] = 0

            if cfg.dynamic_food:
                food_timers[~food_active] += 1
                respawned = (~food_active) & (food_timers >= cfg.respawn_delay)
                food_active[respawned] = True
                food_timers[respawned] = 0

        noise = cfg.noise * rng.uniform(-np.pi, np.pi, size=cfg.N)
        theta = np.angle(total_vector) + noise

        pos[:, 0] = (pos[:, 0] + cfg.speed * np.cos(theta)) % cfg.L
        pos[:, 1] = (pos[:, 1] + cfg.speed * np.sin(theta)) % cfg.L

        if cfg.use_hunger:
            hunger = np.minimum(cfg.max_hunger, hunger + cfg.hunger_increase)

        cm = cluster_metrics(pos, cfg)
        pol = polarization(theta)

        total_food_events += food_events_this_step
        total_agents_reached_food += agents_reached_this_step

        history["polarization"].append(pol)
        history["num_clusters"].append(cm["num_clusters"])
        history["avg_cluster_size"].append(cm["avg_cluster_size"])
        history["largest_cluster_size"].append(cm["largest_cluster_size"])
        history["food_events"].append(total_food_events)
        history["agents_reached_food"].append(total_agents_reached_food)
        history["mean_hunger"].append(float(np.mean(hunger)))
        history["hunger_reduction"].append(hunger_reduction_this_step)

        fragmented = cm["num_clusters"] > 1

        if fragmented and not currently_fragmented:
            currently_fragmented = True
            fragmentation_start = t

        if currently_fragmented and not fragmented:
            regrouping_times.append(t - fragmentation_start)
            currently_fragmented = False
            fragmentation_start = None

    summary = {
        "mean_polarization": float(np.mean(history["polarization"])),
        "final_polarization": float(history["polarization"][-1]),
        "mean_num_clusters": float(np.mean(history["num_clusters"])),
        "mean_avg_cluster_size": float(np.mean(history["avg_cluster_size"])),
        "mean_largest_cluster_size": float(np.mean(history["largest_cluster_size"])),
        "time_until_food_reached": first_food_time,
        "food_event_rate": float(total_food_events / cfg.steps),
        "agent_food_reach_rate": float(total_agents_reached_food / (cfg.N * cfg.steps)),
        "mean_hunger": float(np.mean(history["mean_hunger"])),
        "mean_hunger_reduction": float(np.mean(history["hunger_reduction"])),
        "mean_regrouping_time": None if not regrouping_times else float(np.mean(regrouping_times)),
        "total_food_events": int(total_food_events),
        "total_agents_reached_food": int(total_agents_reached_food),
    }

    final_state = {
        "pos": pos.copy(),
        "theta": theta.copy(),
        "food_positions": food_positions.copy(),
        "food_active": food_active.copy(),
    }

    return history, summary, final_state


def aggregate_summaries(summaries):
    result = {}

    for key in summaries[0].keys():
        if key == "seed":
            continue

        values = [s[key] for s in summaries if s[key] is not None]

        if len(values) == 0:
            result[key] = {"mean": None, "std": None}
        else:
            result[key] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
            }

    return result


def run_repeated(cfg, seeds):
    summaries = []

    for seed in seeds:
        _, summary, _ = run_single(replace(cfg, seed=seed))
        summaries.append(summary)

    return aggregate_summaries(summaries)


def run_repeated_with_histories(cfg, seeds):
    histories = []
    summaries = []
    final_states = []

    for seed in seeds:
        run_cfg = replace(cfg, seed=seed)
        history, summary, final_state = run_single(run_cfg)

        summary["seed"] = seed

        histories.append({"seed": seed, "history": history})
        summaries.append(summary)
        final_states.append({"seed": seed, "final_state": final_state})

    aggregated = aggregate_summaries(summaries)
    return histories, summaries, final_states, aggregated


def experiment_0_baseline(seeds):
    noise_values = np.linspace(0.0, 0.5, 6)
    results = {}

    for noise in noise_values:
        cfg = Config(use_food=False, noise=float(noise))
        results[f"noise={noise:.2f}"] = run_repeated(cfg, seeds)

    return results


def experiment_1_food_strength(seeds):
    food_strengths = np.linspace(0.0, 8.0, 9)
    results = {}

    for w_food in food_strengths:
        cfg = Config(
            use_food=True,
            dynamic_food=False,
            use_hunger=False,
            w_food=float(w_food),
            noise=0.05,
        )
        results[f"w_food={w_food:.2f}"] = run_repeated(cfg, seeds)

    return results


def experiment_2_food_placement(seeds):
    placements = {
        "symmetric": ((8.0, 16.0), (24.0, 16.0)),
        "asymmetric": ((8.0, 8.0), (26.0, 20.0)),
        "single_center": ((16.0, 16.0),),
        "four_sources": ((8.0, 8.0), (8.0, 24.0), (24.0, 8.0), (24.0, 24.0)),
    }

    results = {}

    for name, food_positions in placements.items():
        cfg = Config(
            use_food=True,
            dynamic_food=False,
            use_hunger=False,
            food_positions=food_positions,
            w_food=4.0,
            noise=0.05,
            clustered_initialisation=False,
        )
        results[name] = run_repeated(cfg, seeds)

    return results


def experiment_3_noise_with_food(seeds):
    noise_values = np.linspace(0.0, 0.5, 6)

    results = {
        "without_food": {},
        "with_food": {},
    }

    for noise in noise_values:
        cfg_without = Config(use_food=False, noise=float(noise))

        cfg_with = Config(
            use_food=True,
            dynamic_food=False,
            use_hunger=False,
            w_food=4.0,
            noise=float(noise),
        )

        results["without_food"][f"noise={noise:.2f}"] = run_repeated(cfg_without, seeds)
        results["with_food"][f"noise={noise:.2f}"] = run_repeated(cfg_with, seeds)

    return results


def experiment_4_dynamic_food_and_hunger(seeds):
    configs = {
        "dynamic_without_hunger": Config(
            use_food=True,
            dynamic_food=True,
            use_hunger=False,
            w_food=4.0,
            noise=0.05,
            respawn_delay=120,
        ),
        "dynamic_with_hunger": Config(
            use_food=True,
            dynamic_food=True,
            use_hunger=True,
            w_food=4.0,
            noise=0.05,
            initial_hunger=0.1,
            hunger_increase=0.01,
            max_hunger=3.0,
            respawn_delay=120,
        ),
    }

    results = {}

    for name, cfg in configs.items():
        results[name] = run_repeated(cfg, seeds)

    return results


def get_experiment_conditions(name):
    if name == "0":
        return {
            f"noise={noise:.2f}": Config(use_food=False, noise=float(noise))
            for noise in np.linspace(0.0, 0.5, 6)
        }

    if name == "1":
        return {
            f"w_food={w_food:.2f}": Config(
                use_food=True,
                dynamic_food=False,
                use_hunger=False,
                w_food=float(w_food),
                noise=0.05,
            )
            for w_food in np.linspace(0.0, 8.0, 9)
        }

    if name == "2":
        placements = {
            "symmetric": ((8.0, 16.0), (24.0, 16.0)),
            "asymmetric": ((8.0, 8.0), (26.0, 20.0)),
            "single_center": ((16.0, 16.0),),
            "four_sources": ((8.0, 8.0), (8.0, 24.0), (24.0, 8.0), (24.0, 24.0)),
        }

        return {
            placement_name: Config(
                use_food=True,
                dynamic_food=False,
                use_hunger=False,
                food_positions=food_positions,
                w_food=4.0,
                noise=0.05,
                clustered_initialisation=False,

            )
            for placement_name, food_positions in placements.items()
        }

    if name == "3":
        conditions = {}

        for noise in np.linspace(0.0, 0.5, 6):
            conditions[f"without_food/noise={noise:.2f}"] = Config(
                use_food=False,
                noise=float(noise),
            )

            conditions[f"with_food/noise={noise:.2f}"] = Config(
                use_food=True,
                dynamic_food=False,
                use_hunger=False,
                w_food=4.0,
                noise=float(noise),
            )

        return conditions

    if name == "4":
        return {
            "dynamic_without_hunger": Config(
                use_food=True,
                dynamic_food=True,
                use_hunger=False,
                w_food=4.0,
                noise=0.05,
                respawn_delay=120,
            ),
            "dynamic_with_hunger": Config(
                use_food=True,
                dynamic_food=True,
                use_hunger=True,
                w_food=4.0,
                noise=0.05,
                initial_hunger=0.1,
                hunger_increase=0.01,
                max_hunger=3.0,
                respawn_delay=120,
            ),
        }

    raise ValueError("Unknown experiment. Use: 0, 1, 2, 3, or 4.")


def flatten_results(results, prefix=""):
    rows = []

    if isinstance(results, dict):
        is_metric_summary = all(
            isinstance(v, dict) and "mean" in v and "std" in v
            for v in results.values()
        )

        if is_metric_summary:
            row = {"condition": prefix.strip("/")}
            for metric, values in results.items():
                row[f"{metric}_mean"] = values["mean"]
                row[f"{metric}_std"] = values["std"]
            rows.append(row)
        else:
            for key, value in results.items():
                new_prefix = f"{prefix}/{key}" if prefix else str(key)
                rows.extend(flatten_results(value, new_prefix))

    return rows


def save_results_csv(results, filename):
    rows = flatten_results(results)

    if not rows:
        print("No results to save.")
        return

    fields = sorted(set().union(*(row.keys() for row in rows)))

    if "condition" in fields:
        fields.remove("condition")
        fields = ["condition"] + fields

    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved CSV: {filename}")


def save_seed_summaries_csv(summaries, filename):
    if not summaries:
        return

    fields = sorted(set().union(*(row.keys() for row in summaries)))

    if "condition" in fields:
        fields.remove("condition")
        fields = ["condition"] + fields

    if "seed" in fields:
        fields.remove("seed")
        fields = ["condition", "seed"] + [f for f in fields if f != "condition"]

    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)

    print(f"Saved seed summaries: {filename}")


def save_history_csv(history, filename):
    fields = ["step"] + list(history.keys())

    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for step in range(len(history["polarization"])):
            row = {"step": step}
            for key, values in history.items():
                row[key] = values[step]
            writer.writerow(row)

    print(f"Saved history: {filename}")


def make_json_safe(value):
    if isinstance(value, tuple):
        return [make_json_safe(v) for v in value]
    if isinstance(value, list):
        return [make_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {k: make_json_safe(v) for k, v in value.items()}
    return value


def save_config(cfg, filename):
    config_dict = make_json_safe(asdict(cfg))

    with open(filename, "w") as f:
        json.dump(config_dict, f, indent=4)

    print(f"Saved config: {filename}")


def read_csv_rows(filename):
    with open(filename, newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def extract_parameter(condition, parameter_name):
    parts = condition.split("/")

    for part in parts:
        if part.startswith(parameter_name + "="):
            return float(part.split("=")[1])

    return None


def apply_report_plot_style():
    plt.rcParams.update({
        "figure.figsize": (8, 5),
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "axes.grid": True,
        "grid.alpha": 0.3,
    })


def collect_metric_series(rows, parameter_name, metric_name):
    x_values = []
    means = []
    stds = []

    for row in rows:
        x = extract_parameter(row["condition"], parameter_name)
        if x is None:
            continue

        mean_key = f"{metric_name}_mean"
        std_key = f"{metric_name}_std"

        if mean_key not in row or row[mean_key] in ("", None):
            continue

        x_values.append(x)
        means.append(float(row[mean_key]))
        stds.append(float(row[std_key]) if row.get(std_key) not in ("", None) else 0.0)

    if not x_values:
        return None, None, None

    order = np.argsort(x_values)
    return np.array(x_values)[order], np.array(means)[order], np.array(stds)[order]


def plot_metric_with_errorbars(rows, parameter_name, metric_name, xlabel, ylabel, title, filename):
    apply_report_plot_style()

    x_values, means, stds = collect_metric_series(rows, parameter_name, metric_name)

    if x_values is None:
        return

    plt.figure()
    plt.errorbar(x_values, means, yerr=stds, marker="o", linewidth=2, capsize=5)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

    print(f"Saved plot: {filename}")


def plot_two_panel_metric_figure(
    rows,
    parameter_name,
    top_metric,
    bottom_metric,
    xlabel,
    top_ylabel,
    bottom_ylabel,
    top_title,
    bottom_title,
    filename,
):
    apply_report_plot_style()

    x1, y1, e1 = collect_metric_series(rows, parameter_name, top_metric)
    x2, y2, e2 = collect_metric_series(rows, parameter_name, bottom_metric)

    if x1 is None or x2 is None:
        return

    fig, axes = plt.subplots(2, 1, figsize=(8, 9), sharex=True)

    axes[0].errorbar(x1, y1, yerr=e1, marker="o", linewidth=2, capsize=5)
    axes[0].set_ylabel(top_ylabel)
    axes[0].set_title(top_title)
    axes[0].grid(True, alpha=0.3)

    axes[1].errorbar(x2, y2, yerr=e2, marker="o", linewidth=2, capsize=5)
    axes[1].set_xlabel(xlabel)
    axes[1].set_ylabel(bottom_ylabel)
    axes[1].set_title(bottom_title)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

    print(f"Saved two-panel figure: {filename}")


def plot_grouped_metric_with_errorbars(
    rows,
    group_names,
    parameter_name,
    metric_name,
    xlabel,
    ylabel,
    title,
    filename,
):
    apply_report_plot_style()
    plt.figure()

    for group_name in group_names:
        group_rows = [row for row in rows if row["condition"].startswith(group_name + "/")]
        x_values, means, stds = collect_metric_series(group_rows, parameter_name, metric_name)

        if x_values is None:
            continue

        plt.errorbar(x_values, means, yerr=stds, marker="o", linewidth=2, capsize=5, label=group_name)

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

    print(f"Saved plot: {filename}")


def plot_bar_metric(rows, metric_name, ylabel, title, filename):
    apply_report_plot_style()

    labels = []
    means = []
    stds = []

    for row in rows:
        labels.append(row["condition"])

        mean_key = f"{metric_name}_mean"
        std_key = f"{metric_name}_std"

        if row.get(mean_key) in ("", None):
            means.append(np.nan)
            stds.append(0.0)
        else:
            means.append(float(row[mean_key]))
            stds.append(float(row[std_key]) if row.get(std_key) not in ("", None) else 0.0)

    x = np.arange(len(labels))

    plt.figure(figsize=(9, 5))
    plt.bar(x, means, yerr=stds, capsize=5)
    plt.xticks(x, labels, rotation=25, ha="right")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

    print(f"Saved plot: {filename}")


def plot_tradeoff_scatter(rows, x_metric, y_metric, label_metric, xlabel, ylabel, title, filename):
    apply_report_plot_style()

    x_values = []
    y_values = []
    labels = []

    for row in rows:
        x_key = f"{x_metric}_mean"
        y_key = f"{y_metric}_mean"

        if x_key not in row or y_key not in row:
            continue

        if row[x_key] in ("", None) or row[y_key] in ("", None):
            continue

        x_values.append(float(row[x_key]))
        y_values.append(float(row[y_key]))
        labels.append(extract_parameter(row["condition"], label_metric))

    if not x_values:
        return

    plt.figure()
    plt.scatter(x_values, y_values, s=80)

    for x, y, label in zip(x_values, y_values, labels):
        if label is not None:
            plt.annotate(f"{label:.1f}", (x, y), textcoords="offset points", xytext=(5, 5))

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

    print(f"Saved trade-off plot: {filename}")


def plot_history(history, metric_name, ylabel, title, filename):
    apply_report_plot_style()

    values = history[metric_name]
    steps = np.arange(len(values))

    plt.figure()
    plt.plot(steps, values, linewidth=2)
    plt.xlabel("Time step")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

    print(f"Saved plot: {filename}")


def plot_multiple_histories(history, metric_names, labels, ylabel, title, filename):
    apply_report_plot_style()

    steps = np.arange(len(history[metric_names[0]]))

    plt.figure()

    for metric_name, label in zip(metric_names, labels):
        plt.plot(steps, history[metric_name], linewidth=2, label=label)

    plt.xlabel("Time step")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

    print(f"Saved plot: {filename}")


def plot_swarm_snapshot(final_state, cfg, title, filename):
    apply_report_plot_style()

    pos = final_state["pos"]
    theta = final_state["theta"]

    n_clusters, labels, sizes = cluster_labels(pos, cfg)

    plt.figure(figsize=(6.5, 6.5))

    plt.scatter(
        pos[:, 0],
        pos[:, 1],
        c=labels,
        cmap="tab20",
        s=18,
        alpha=0.85,
        label="Agents",
    )

    plt.quiver(
        pos[:, 0],
        pos[:, 1],
        np.cos(theta),
        np.sin(theta),
        labels,
        cmap="tab20",
        angles="xy",
        scale_units="xy",
        scale=2.7,
        width=0.002,
        alpha=0.9,
    )

    if cfg.use_food:
        food_positions = final_state["food_positions"]
        food_active = final_state["food_active"]

        active_food = food_positions[food_active]
        inactive_food = food_positions[~food_active]

        if len(active_food) > 0:
            plt.scatter(
                active_food[:, 0],
                active_food[:, 1],
                marker="*",
                s=260,
                c="red",
                edgecolors="black",
                linewidths=0.8,
                label="Active food",
            )

        if len(inactive_food) > 0:
            plt.scatter(
                inactive_food[:, 0],
                inactive_food[:, 1],
                marker="x",
                s=140,
                c="gray",
                linewidths=2,
                label="Inactive food",
            )

    plt.xlim(0, cfg.L)
    plt.ylim(0, cfg.L)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"{title}\nDetected clusters: {n_clusters}")
    plt.gca().set_aspect("equal")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

    print(f"Saved colored swarm snapshot: {filename}")


def generate_plots_for_experiment(experiment_name, csv_path, plots_dir):
    rows = read_csv_rows(csv_path)

    if not rows:
        return

    if experiment_name == "0":
        parameter = "noise"

        plot_two_panel_metric_figure(
            rows,
            parameter,
            "mean_polarization",
            "mean_num_clusters",
            "Noise level",
            "Mean polarization",
            "Mean number of clusters",
            "Effect of noise on swarm alignment",
            "Effect of noise on subgroup formation",
            os.path.join(plots_dir, "exp0_combined_alignment_and_clusters.png"),
        )

        plot_metric_with_errorbars(
            rows, parameter, "mean_polarization",
            "Noise level", "Mean polarization",
            "Experiment 0: Effect of noise on polarization",
            os.path.join(plots_dir, "exp0_noise_vs_polarization.png"),
        )

        plot_metric_with_errorbars(
            rows, parameter, "mean_num_clusters",
            "Noise level", "Mean number of clusters",
            "Experiment 0: Effect of noise on subgroup formation",
            os.path.join(plots_dir, "exp0_noise_vs_num_clusters.png"),
        )

        plot_metric_with_errorbars(
            rows, parameter, "mean_largest_cluster_size",
            "Noise level", "Mean largest cluster size",
            "Experiment 0: Effect of noise on largest cluster size",
            os.path.join(plots_dir, "exp0_noise_vs_largest_cluster.png"),
        )

        plot_metric_with_errorbars(
            rows, parameter, "mean_avg_cluster_size",
            "Noise level", "Mean average cluster size",
            "Experiment 0: Effect of noise on average cluster size",
            os.path.join(plots_dir, "exp0_noise_vs_avg_cluster_size.png"),
        )

    elif experiment_name == "1":
        parameter = "w_food"

        plot_two_panel_metric_figure(
            rows,
            parameter,
            "mean_polarization",
            "mean_num_clusters",
            "Food attraction strength",
            "Mean polarization",
            "Mean number of clusters",
            "Effect of food attraction on swarm alignment",
            "Effect of food attraction on subgroup formation",
            os.path.join(plots_dir, "exp1_combined_alignment_and_clusters.png"),
        )

        plot_two_panel_metric_figure(
            rows,
            parameter,
            "time_until_food_reached",
            "food_event_rate",
            "Food attraction strength",
            "Time until first food reached",
            "Food event rate",
            "Effect of food attraction on reaching food",
            "Effect of food attraction on food event rate",
            os.path.join(plots_dir, "exp1_combined_food_reaching.png"),
        )

        plot_metric_with_errorbars(
            rows, parameter, "mean_polarization",
            "Food attraction strength", "Mean polarization",
            "Experiment 1: Effect of food attraction on polarization",
            os.path.join(plots_dir, "exp1_food_strength_vs_polarization.png"),
        )

        plot_metric_with_errorbars(
            rows, parameter, "mean_num_clusters",
            "Food attraction strength", "Mean number of clusters",
            "Experiment 1: Effect of food attraction on subgroup formation",
            os.path.join(plots_dir, "exp1_food_strength_vs_num_clusters.png"),
        )

        plot_metric_with_errorbars(
            rows, parameter, "mean_largest_cluster_size",
            "Food attraction strength", "Mean largest cluster size",
            "Experiment 1: Effect of food attraction on largest cluster size",
            os.path.join(plots_dir, "exp1_food_strength_vs_largest_cluster.png"),
        )

        plot_metric_with_errorbars(
            rows, parameter, "mean_avg_cluster_size",
            "Food attraction strength", "Mean average cluster size",
            "Experiment 1: Effect of food attraction on average cluster size",
            os.path.join(plots_dir, "exp1_food_strength_vs_avg_cluster_size.png"),
        )

        plot_metric_with_errorbars(
            rows, parameter, "time_until_food_reached",
            "Food attraction strength", "Time until first food reached",
            "Experiment 1: Food attraction and time to reach food",
            os.path.join(plots_dir, "exp1_food_strength_vs_food_time.png"),
        )

        plot_metric_with_errorbars(
            rows, parameter, "food_event_rate",
            "Food attraction strength", "Food event rate",
            "Experiment 1: Food attraction and food event rate",
            os.path.join(plots_dir, "exp1_food_strength_vs_food_event_rate.png"),
        )

        plot_metric_with_errorbars(
            rows, parameter, "agent_food_reach_rate",
            "Food attraction strength", "Agent food reach rate",
            "Experiment 1: Food attraction and agent food reach rate",
            os.path.join(plots_dir, "exp1_food_strength_vs_agent_food_reach_rate.png"),
        )

        plot_tradeoff_scatter(
            rows,
            "mean_polarization",
            "food_event_rate",
            "w_food",
            "Mean polarization",
            "Food event rate",
            "Experiment 1: Cohesion-resource trade-off",
            os.path.join(plots_dir, "exp1_tradeoff_polarization_vs_food_rate.png"),
        )

        plot_tradeoff_scatter(
            rows,
            "mean_polarization",
            "mean_num_clusters",
            "w_food",
            "Mean polarization",
            "Mean number of clusters",
            "Experiment 1: Cohesion-fragmentation trade-off",
            os.path.join(plots_dir, "exp1_tradeoff_polarization_vs_clusters.png"),
        )

    elif experiment_name == "2":
        plot_bar_metric(
            rows, "mean_polarization",
            "Mean polarization",
            "Experiment 2: Food placement and polarization",
            os.path.join(plots_dir, "exp2_placement_vs_polarization.png"),
        )

        plot_bar_metric(
            rows, "mean_num_clusters",
            "Mean number of clusters",
            "Experiment 2: Food placement and subgroup formation",
            os.path.join(plots_dir, "exp2_placement_vs_num_clusters.png"),
        )

        plot_bar_metric(
            rows, "mean_largest_cluster_size",
            "Mean largest cluster size",
            "Experiment 2: Food placement and largest cluster size",
            os.path.join(plots_dir, "exp2_placement_vs_largest_cluster.png"),
        )

        plot_bar_metric(
            rows, "time_until_food_reached",
            "Time until first food reached",
            "Experiment 2: Food placement and time to reach food",
            os.path.join(plots_dir, "exp2_placement_vs_food_time.png"),
        )

    elif experiment_name == "3":
        plot_grouped_metric_with_errorbars(
            rows, ["without_food", "with_food"], "noise", "mean_polarization",
            "Noise level", "Mean polarization",
            "Experiment 3: Noise and polarization with/without food",
            os.path.join(plots_dir, "exp3_noise_vs_polarization.png"),
        )

        plot_grouped_metric_with_errorbars(
            rows, ["without_food", "with_food"], "noise", "mean_num_clusters",
            "Noise level", "Mean number of clusters",
            "Experiment 3: Noise and subgroup formation with/without food",
            os.path.join(plots_dir, "exp3_noise_vs_num_clusters.png"),
        )

        plot_grouped_metric_with_errorbars(
            rows, ["without_food", "with_food"], "noise", "mean_largest_cluster_size",
            "Noise level", "Mean largest cluster size",
            "Experiment 3: Noise and largest cluster size with/without food",
            os.path.join(plots_dir, "exp3_noise_vs_largest_cluster.png"),
        )

    elif experiment_name == "4":
        plot_bar_metric(
            rows, "mean_polarization",
            "Mean polarization",
            "Experiment 4: Dynamic food/hunger and polarization",
            os.path.join(plots_dir, "exp4_dynamic_hunger_vs_polarization.png"),
        )

        plot_bar_metric(
            rows, "mean_num_clusters",
            "Mean number of clusters",
            "Experiment 4: Dynamic food/hunger and subgroup formation",
            os.path.join(plots_dir, "exp4_dynamic_hunger_vs_num_clusters.png"),
        )

        plot_bar_metric(
            rows, "food_event_rate",
            "Food event rate",
            "Experiment 4: Dynamic food/hunger and food event rate",
            os.path.join(plots_dir, "exp4_dynamic_hunger_vs_food_event_rate.png"),
        )

        plot_bar_metric(
            rows, "agent_food_reach_rate",
            "Agent food reach rate",
            "Experiment 4: Dynamic food/hunger and agent food reach rate",
            os.path.join(plots_dir, "exp4_dynamic_hunger_vs_agent_food_rate.png"),
        )

        plot_bar_metric(
            rows, "mean_hunger",
            "Mean hunger",
            "Experiment 4: Dynamic food/hunger and mean hunger",
            os.path.join(plots_dir, "exp4_dynamic_hunger_vs_mean_hunger.png"),
        )

        plot_bar_metric(
            rows, "mean_hunger_reduction",
            "Mean hunger reduction",
            "Experiment 4: Dynamic food/hunger and hunger reduction",
            os.path.join(plots_dir, "exp4_dynamic_hunger_vs_hunger_reduction.png"),
        )

        plot_bar_metric(
            rows, "mean_regrouping_time",
            "Mean regrouping time",
            "Experiment 4: Dynamic food/hunger and regrouping time",
            os.path.join(plots_dir, "exp4_dynamic_hunger_vs_regrouping_time.png"),
        )


def run_experiment_structured(experiment_name, seeds, output_root, save_histories=True):
    experiment_dir = os.path.join(output_root, f"experiment_{experiment_name}")
    summaries_dir = os.path.join(experiment_dir, "summaries")
    histories_dir = os.path.join(experiment_dir, "histories")
    configs_dir = os.path.join(experiment_dir, "configs")
    plots_dir = os.path.join(experiment_dir, "plots")
    snapshots_dir = os.path.join(experiment_dir, "snapshots")

    os.makedirs(summaries_dir, exist_ok=True)
    os.makedirs(histories_dir, exist_ok=True)
    os.makedirs(configs_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(snapshots_dir, exist_ok=True)

    conditions = get_experiment_conditions(experiment_name)

    results = {}
    all_seed_summaries = []

    for condition_name, cfg in conditions.items():
        safe_condition_name = condition_name.replace("/", "_").replace("=", "_")

        print(f"\nRunning condition: {condition_name}")

        save_config(cfg, os.path.join(configs_dir, f"{safe_condition_name}_config.json"))

        histories, seed_summaries, final_states, aggregated = run_repeated_with_histories(cfg, seeds)

        results[condition_name] = aggregated

        for summary in seed_summaries:
            row = dict(summary)
            row["condition"] = condition_name
            all_seed_summaries.append(row)

        if save_histories:
            first_history = histories[0]["history"]
            first_seed = histories[0]["seed"]

            save_history_csv(
                first_history,
                os.path.join(histories_dir, f"{safe_condition_name}_seed_{first_seed}_history.csv"),
            )

            plot_history(
                first_history,
                "polarization",
                "Polarization",
                f"{condition_name}: polarization over time",
                os.path.join(plots_dir, f"{safe_condition_name}_polarization_time.png"),
            )

            plot_history(
                first_history,
                "num_clusters",
                "Number of clusters",
                f"{condition_name}: clusters over time",
                os.path.join(plots_dir, f"{safe_condition_name}_clusters_time.png"),
            )

            plot_history(
                first_history,
                "largest_cluster_size",
                "Largest cluster size",
                f"{condition_name}: largest cluster size over time",
                os.path.join(plots_dir, f"{safe_condition_name}_largest_cluster_time.png"),
            )

            plot_history(
                first_history,
                "avg_cluster_size",
                "Average cluster size",
                f"{condition_name}: average cluster size over time",
                os.path.join(plots_dir, f"{safe_condition_name}_avg_cluster_time.png"),
            )

            if cfg.use_food:
                plot_multiple_histories(
                    first_history,
                    ["food_events", "agents_reached_food"],
                    ["Food events", "Agents reached food"],
                    "Cumulative count",
                    f"{condition_name}: food reaching over time",
                    os.path.join(plots_dir, f"{safe_condition_name}_food_reaching_time.png"),
                )

            if cfg.use_hunger:
                plot_multiple_histories(
                    first_history,
                    ["mean_hunger", "hunger_reduction"],
                    ["Mean hunger", "Hunger reduction"],
                    "Value",
                    f"{condition_name}: hunger dynamics over time",
                    os.path.join(plots_dir, f"{safe_condition_name}_hunger_time.png"),
                )

        first_final_state = final_states[0]["final_state"]
        first_seed = final_states[0]["seed"]

        plot_swarm_snapshot(
            first_final_state,
            cfg,
            f"{condition_name}: final swarm snapshot, seed {first_seed}",
            os.path.join(snapshots_dir, f"{safe_condition_name}_seed_{first_seed}_snapshot.png"),
        )

    aggregated_csv_path = os.path.join(summaries_dir, f"experiment_{experiment_name}_aggregated.csv")
    seed_csv_path = os.path.join(summaries_dir, f"experiment_{experiment_name}_per_seed.csv")

    save_results_csv(results, aggregated_csv_path)
    save_seed_summaries_csv(all_seed_summaries, seed_csv_path)

    generate_plots_for_experiment(experiment_name, aggregated_csv_path, plots_dir)

    return results


def print_results(results, indent=0):
    space = " " * indent

    if isinstance(results, dict):
        for key, value in results.items():
            print(f"{space}{key}:")
            print_results(value, indent + 4)
    else:
        print(f"{space}{results}")


def run_selected_experiment(name, seeds):
    if name == "single":
        _, summary, _ = run_single(Config())
        return {"single": {k: {"mean": v, "std": 0.0} for k, v in summary.items()}}

    if name == "0":
        return experiment_0_baseline(seeds)

    if name == "1":
        return experiment_1_food_strength(seeds)

    if name == "2":
        return experiment_2_food_placement(seeds)

    if name == "3":
        return experiment_3_noise_with_food(seeds)

    if name == "4":
        return experiment_4_dynamic_food_and_hunger(seeds)

    if name == "all":
        return {
            "experiment_0_baseline": experiment_0_baseline(seeds),
            "experiment_1_food_strength": experiment_1_food_strength(seeds),
            "experiment_2_food_placement": experiment_2_food_placement(seeds),
            "experiment_3_noise_with_food": experiment_3_noise_with_food(seeds),
            "experiment_4_dynamic_food_and_hunger": experiment_4_dynamic_food_and_hunger(seeds),
        }

    raise ValueError("Unknown experiment. Use: single, 0, 1, 2, 3, 4, or all.")


def main():
    parser = argparse.ArgumentParser(description="Food-driven Vicsek model experiments")

    parser.add_argument(
        "--experiment",
        type=str,
        default="single",
        help="Experiment to run: single, 0, 1, 2, 3, 4, or all",
    )

    parser.add_argument(
        "--seeds",
        type=int,
        default=10,
        help="Number of random seeds for repeated experiments",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="results",
        help="Folder for output files",
    )

    parser.add_argument(
        "--structured",
        action="store_true",
        help="Use structured output with configs, histories, plots, and snapshots",
    )

    parser.add_argument(
        "--no-histories",
        action="store_true",
        help="Do not save example histories for each condition",
    )

    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    seeds = range(args.seeds)

    print(f"Running experiment: {args.experiment}")
    print(f"Number of seeds: {args.seeds}")

    if args.structured:
        if args.experiment == "single":
            cfg = Config()
            save_config(cfg, os.path.join(args.output, "single_config.json"))
            history, summary, final_state = run_single(cfg)

            print_results(summary)

            save_history_csv(history, os.path.join(args.output, "single_history.csv"))

            plot_history(
                history,
                "polarization",
                "Polarization",
                "Single run: polarization over time",
                os.path.join(args.output, "single_polarization_time.png"),
            )

            plot_history(
                history,
                "num_clusters",
                "Number of clusters",
                "Single run: clusters over time",
                os.path.join(args.output, "single_clusters_time.png"),
            )

            plot_history(
                history,
                "largest_cluster_size",
                "Largest cluster size",
                "Single run: largest cluster size over time",
                os.path.join(args.output, "single_largest_cluster_time.png"),
            )

            plot_history(
                history,
                "avg_cluster_size",
                "Average cluster size",
                "Single run: average cluster size over time",
                os.path.join(args.output, "single_avg_cluster_time.png"),
            )

            if cfg.use_food:
                plot_multiple_histories(
                    history,
                    ["food_events", "agents_reached_food"],
                    ["Food events", "Agents reached food"],
                    "Cumulative count",
                    "Single run: food reaching over time",
                    os.path.join(args.output, "single_food_reaching_time.png"),
                )

            if cfg.use_hunger:
                plot_multiple_histories(
                    history,
                    ["mean_hunger", "hunger_reduction"],
                    ["Mean hunger", "Hunger reduction"],
                    "Value",
                    "Single run: hunger dynamics over time",
                    os.path.join(args.output, "single_hunger_time.png"),
                )

            plot_swarm_snapshot(
                final_state,
                cfg,
                "Single run: final swarm snapshot",
                os.path.join(args.output, "single_snapshot.png"),
            )

        elif args.experiment == "all":
            for experiment_name in ["0", "1", "2", "3", "4"]:
                results = run_experiment_structured(
                    experiment_name,
                    seeds,
                    args.output,
                    save_histories=not args.no_histories,
                )
                print_results(results)

        else:
            results = run_experiment_structured(
                args.experiment,
                seeds,
                args.output,
                save_histories=not args.no_histories,
            )
            print_results(results)

    else:
        results = run_selected_experiment(args.experiment, seeds)
        print_results(results)

        csv_path = os.path.join(args.output, f"experiment_{args.experiment}.csv")
        save_results_csv(results, csv_path)


if __name__ == "__main__":
    main()
