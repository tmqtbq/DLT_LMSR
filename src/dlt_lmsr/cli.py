"""命令行入口。

Usage:
    dlt fetch    --pages 40 --out data/history.csv
    dlt analyze  --input data/history.csv
    dlt predict  --input data/history.csv --strategy topk
    dlt backtest --input data/history.csv --window 200
"""

from __future__ import annotations

import logging
from pathlib import Path

import click
import numpy as np
from rich.console import Console
from rich.table import Table

from . import BACK_POOL, FRONT_POOL, __version__
from .backtest import run_backtest
from .features import build_features, parity_large_zone_stats
from .fetcher import fetch_history
from .model import compute_probability
from .predictor import recommend
from .storage import load_csv, save_csv

console = Console()
log = logging.getLogger("dlt")


@click.group()
@click.version_option(__version__, prog_name="dlt-lmsr")
@click.option("-v", "--verbose", is_flag=True, help="打开调试日志")
def main(verbose: bool) -> None:
    """大乐透 LMSR 概率建模 CLI。

    免责声明:彩票号码理论上不可预测,本工具仅供学习。
    """
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
    )


@main.command()
@click.option("--out", "out_path", default="data/history.csv", show_default=True)
@click.option("--min-count", default=1200, show_default=True,
              help="最小期数,若数据源不足则回退合成")
@click.option("--no-fallback", is_flag=True, help="禁用合成数据回退,仅用真实源")
def fetch(out_path: str, min_count: int, no_fallback: bool) -> None:
    """抓取历史开奖数据并落盘 CSV。"""
    records, source = fetch_history(
        min_count=min_count,
        allow_synth_fallback=not no_fallback,
    )
    n = save_csv(out_path, records)
    console.print(
        f"[green]数据源[/]: {source}   [green]已保存[/]: {n} 期  →  {out_path}"
    )
    if source == "synth":
        console.print(
            "[yellow]提示[/]: 当前是合成数据(用于 demo)。"
            "若需真实开奖,确认网络可达 500.com 后重跑 `dlt fetch --no-fallback`。"
        )


@main.command()
@click.option("--input", "input_path", default="data/history.csv", show_default=True)
@click.option("--b", "b", default=1.0, show_default=True, type=float, help="LMSR 温度参数")
def analyze(input_path: str, b: float) -> None:
    """对历史做特征分析,打印前区/后区号码概率与低效信号。"""
    history = load_csv(input_path)
    console.print(f"[cyan]加载 {len(history)} 期历史[/]  first={history[0].issue}  last={history[-1].issue}")

    ff = build_features(history, is_front=True)
    fb = build_features(history, is_front=False)
    pf = compute_probability(ff, b=b)
    pb = compute_probability(fb, b=b)

    # 宏观统计
    stats = parity_large_zone_stats(history)
    console.print(
        "[bold]宏观特征[/]  "
        f"前区奇数均值={stats['odd_mean']:.2f}  "
        f"大号(>=18)均值={stats['large_mean']:.2f}  "
        f"三区均值={stats['zone_mean']}"
    )

    # 前区表
    _print_prob_table("前区 (1..35)", pf.p, top=10)
    console.print(
        f"前区 KL(p||uniform) = [bold]{pf.kl:.4f}[/]    "
        f"入场信号: {'是' if pf.entry else '否'}"
    )

    _print_prob_table("后区 (1..12)", pb.p, top=5)
    console.print(
        f"后区 KL(p||uniform) = [bold]{pb.kl:.4f}[/]    "
        f"入场信号: {'是' if pb.entry else '否'}"
    )

    console.print(
        "\n[dim]注: KL 数值小于约 0.02 nat 基本等价于均匀分布,"
        "此时不存在可利用的低效信号。[/]"
    )


def _print_prob_table(title: str, p: np.ndarray, top: int = 10) -> None:
    order = np.argsort(-p)
    table = Table(title=title, show_lines=False)
    table.add_column("排名", justify="right")
    table.add_column("号码", justify="right")
    table.add_column("隐含概率", justify="right")
    table.add_column("相对均匀倍数", justify="right")
    n = len(p)
    for rank, idx in enumerate(order[:top], start=1):
        table.add_row(
            str(rank),
            f"{idx + 1:02d}",
            f"{p[idx]:.4f}",
            f"{p[idx] * n:.3f}x",
        )
    console.print(table)


@main.command()
@click.option("--input", "input_path", default="data/history.csv", show_default=True)
@click.option("--strategy", type=click.Choice(["topk", "sample", "inefficiency"]),
              default="topk", show_default=True)
@click.option("--n", "n_tickets", default=5, show_default=True)
@click.option("--b", "b", default=1.0, show_default=True, type=float)
@click.option("--seed", default=None, type=int)
def predict(input_path: str, strategy: str, n_tickets: int, b: float, seed: int | None) -> None:
    """基于当前历史生成下一期的号码组合推荐。"""
    history = load_csv(input_path)
    tickets, meta = recommend(
        history,
        n_tickets=n_tickets,
        strategy=strategy,
        b=b,
        seed=seed,
    )
    console.print(f"[bold]策略[/]: {strategy}   b={b}   依据 {len(history)} 期历史")
    console.print(
        f"前区 KL={meta['front_kl']:.4f} (entry={meta['front_entry']})   "
        f"后区 KL={meta['back_kl']:.4f} (entry={meta['back_entry']})"
    )

    table = Table(title=f"推荐 {n_tickets} 注")
    table.add_column("#", justify="right")
    table.add_column("前区", justify="left")
    table.add_column("后区", justify="left")
    table.add_column("log-score", justify="right")
    for i, t in enumerate(tickets, start=1):
        table.add_row(
            str(i),
            " ".join(f"{x:02d}" for x in t.front),
            " ".join(f"{x:02d}" for x in t.back),
            f"{t.score:+.4f}",
        )
    console.print(table)

    if strategy == "inefficiency" and not (meta["front_entry"] and meta["back_entry"]):
        console.print(
            "[yellow]策略 inefficiency 判定当前无显著低效信号,已回退均匀采样。[/]"
        )
    console.print(
        "[dim]提醒:彩票开奖相互独立,上述推荐仅为概率模型输出,"
        "期望收益率为负,请勿用于博彩决策。[/]"
    )


@main.command()
@click.option("--input", "input_path", default="data/history.csv", show_default=True)
@click.option("--window", default=200, show_default=True, type=int)
@click.option("--b", "b", default=1.0, show_default=True, type=float)
@click.option("--strategy", default="topk", show_default=True)
@click.option("--max-periods", default=None, type=int, help="最多回测多少期(默认全部)")
@click.option("--report", "report_path", default=None, help="可选:把逐期细节写到 CSV")
def backtest(input_path: str, window: int, b: float, strategy: str,
             max_periods: int | None, report_path: str | None) -> None:
    """滚动窗口回测,和均匀随机基线对比。"""
    history = load_csv(input_path)
    result = run_backtest(
        history,
        window=window,
        b=b,
        strategy=strategy,
        max_periods=max_periods,
        keep_per_period=report_path is not None,
    )
    console.print(result.summary())

    if report_path:
        import csv
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                ["issue", "pred_front", "pred_back", "actual_front",
                 "actual_back", "hit_front", "hit_back", "kl_front", "kl_back"]
            )
            for row in result.per_period:
                w.writerow([
                    row["issue"],
                    " ".join(f"{x:02d}" for x in row["pred_front"]),
                    " ".join(f"{x:02d}" for x in row["pred_back"]),
                    " ".join(f"{x:02d}" for x in row["actual_front"]),
                    " ".join(f"{x:02d}" for x in row["actual_back"]),
                    row["hit_front"],
                    row["hit_back"],
                    f"{row['kl_front']:.4f}",
                    f"{row['kl_back']:.4f}",
                ])
        console.print(f"逐期明细已写出: {report_path}")

    _ = FRONT_POOL, BACK_POOL  # 保持导入以便将来扩展


if __name__ == "__main__":
    main()
