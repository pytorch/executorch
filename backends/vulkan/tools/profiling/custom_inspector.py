# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

import argparse
import code
import json
import sys
from enum import Enum
from typing import List, Optional

import pandas as pd
from executorch.devtools import Inspector
from executorch.devtools.inspector import TimeScale
from executorch.devtools.inspector._inspector_utils import display_or_print_df


def to_str_remove_spaces(obj) -> str:
    return str(obj).replace(" ", "")


class Mode(Enum):
    PRINT = "print"
    DEBUG = "debug"
    INTERACTIVE = "interactive"
    LLM = "llm"


class OperatorInfo:
    def __init__(self, operator_info):
        self.registered_name = None
        self.output_size = []
        self.args_list = []

        if operator_info is None:
            return

        self.registered_name = operator_info.get("name")
        args = operator_info.get("args", [])

        for arg in args:
            if not isinstance(arg, dict):
                continue
            arg_type = arg.get("type")
            if arg_type in ["TENSOR", "TENSORREF"]:
                self.args_list.append(("tensor", list(arg.get("sizes", []))))
            # elif arg_type in ["INT", "INT_LIST"]:
            #     self.args_list.append(("int", arg.get("value")))

        tensor_indices = [
            i for i, (kind, _) in enumerate(self.args_list) if kind == "tensor"
        ]
        if tensor_indices:
            self.output_size = self.args_list[tensor_indices[-1]][1]

    def display_name(self):
        name = self.registered_name or ""
        parts = name.split(".")
        if len(parts) >= 2:
            name = parts[1]
        return name

    def args_str(self):
        if not self.args_list:
            return None

        tensor_indices = [
            i for i, (kind, _) in enumerate(self.args_list) if kind == "tensor"
        ]
        last_tensor_idx = tensor_indices[-1] if tensor_indices else -1

        parts = []
        t_idx = 0
        i_idx = 0
        for idx, (kind, value) in enumerate(self.args_list):
            if kind == "tensor":
                if idx == last_tensor_idx:
                    continue
                parts.append(f"t{t_idx}={to_str_remove_spaces(value)}")
                t_idx += 1
            elif kind == "int":
                parts.append(f"i{i_idx}={to_str_remove_spaces(value)}")
                i_idx += 1

        return " ".join(parts) if parts else None


class Q8Conv2dOperatorInfo(OperatorInfo):
    def __init__(self, operator_info):
        super().__init__(operator_info)

        if operator_info is None:
            return

        args = operator_info.get("args", [])

        self.input_sizes = self._get_tensor_sizes(args, 0)
        self.kernel_size = self._get_list_value(args, 9)
        self.stride = self._get_list_value(args, 10)
        self.padding = self._get_list_value(args, 11)
        self.dilation = self._get_list_value(args, 12)
        self.groups = self._get_scalar_value(args, 13, default=1)

        self.is_depthwise = "dw" in (self.registered_name or "")
        self.is_pointwise = self.kernel_size == [1, 1]
        self.is_grouped = not self.is_depthwise and self.groups > 1

    @staticmethod
    def matches(operator_info) -> bool:
        name = operator_info.get("name", "")
        return "q8" in name and "conv2d" in name

    def _get_tensor_sizes(self, args, idx):
        if idx < len(args) and isinstance(args[idx], dict):
            return list(args[idx].get("sizes", []))
        return []

    def _get_list_value(self, args, idx):
        if idx < len(args) and isinstance(args[idx], dict):
            return list(args[idx].get("values", []))
        return []

    def _get_scalar_value(self, args, idx, default=None):
        if idx < len(args) and isinstance(args[idx], dict):
            return args[idx].get("value", default)
        return default

    def display_name(self):
        if self.is_depthwise:
            return "Q8Conv2D (DW)"
        elif self.is_pointwise:
            return "Q8Conv2D (PW)"
        elif self.is_grouped:
            return "Q8Conv2D (Grouped)"
        return "Q8Conv2D"

    def args_str(self):
        parts = [f"t0={to_str_remove_spaces(self.input_sizes)}"]
        parts.append(f"k={to_str_remove_spaces(self.kernel_size)}")

        if any(v != 1 for v in self.stride):
            parts.append(f"s={to_str_remove_spaces(self.stride)}")
        if any(v != 1 for v in self.padding):
            parts.append(f"p={to_str_remove_spaces(self.padding)}")
        if any(v != 1 for v in self.dilation):
            parts.append(f"d={to_str_remove_spaces(self.dilation)}")
        if self.groups != 1:
            parts.append(f"groups={self.groups}")

        return ", ".join(parts)


class Q8Conv2dOperatorInfoXNN(OperatorInfo):
    def __init__(self, operator_info):
        super().__init__(operator_info)

        if operator_info is None:
            return

        args = operator_info.get("args", [])
        name = self.registered_name or ""

        # First tensor arg is the input
        self.input_sizes = []
        for arg in args:
            if isinstance(arg, dict) and arg.get("type") in ["TENSOR", "TENSORREF"]:
                self.input_sizes = list(arg.get("sizes", []))
                break

        # Extract named parameters
        named = {}
        for arg in args:
            if isinstance(arg, dict) and "name" in arg:
                if "value" in arg:
                    named[arg["name"]] = arg["value"]
                elif "values" in arg:
                    named[arg["name"]] = arg["values"]

        self.is_depthwise = "DWConv" in name
        is_gemm = "GEMM" in name and "IGEMM" not in name

        if is_gemm:
            self.kernel_size = [1, 1]
            self.stride = [1, 1]
            self.padding = [0, 0]
            self.dilation = [1, 1]
            self.groups = 1
        else:
            self.kernel_size = named.get("kernel_size", [1, 1])
            self.stride = named.get("stride", [1, 1])
            self.padding = named.get("padding", [0, 0])
            self.dilation = named.get("dilation", [1, 1])
            self.groups = named.get("groups", 1)

        self.is_pointwise = self.kernel_size == [1, 1]
        self.is_grouped = not self.is_depthwise and self.groups > 1

    @staticmethod
    def matches(operator_info) -> bool:
        name = operator_info.get("name", "")
        return "Convolution" in name and "QC8" in name

    def display_name(self):
        if self.is_depthwise:
            return "Q8Conv2D (DW)"
        elif self.is_pointwise:
            return "Q8Conv2D (PW)"
        elif self.is_grouped:
            return "Q8Conv2D (Grouped)"
        return "Q8Conv2D"

    def args_str(self):
        parts = [f"t0={to_str_remove_spaces(self.input_sizes)}"]
        parts.append(f"k={to_str_remove_spaces(self.kernel_size)}")

        if any(v != 1 for v in self.stride):
            parts.append(f"s={to_str_remove_spaces(self.stride)}")
        if any(v != 1 for v in self.padding):
            parts.append(f"p={to_str_remove_spaces(self.padding)}")
        if any(v != 1 for v in self.dilation):
            parts.append(f"d={to_str_remove_spaces(self.dilation)}")
        if self.groups != 1:
            parts.append(f"groups={self.groups}")

        return ", ".join(parts)


def get_time_column(df: pd.DataFrame, primary_time_col: str) -> str:
    for col in df.columns:
        if primary_time_col in col.lower():
            return col
    raise ValueError(f"Could not find {primary_time_col} column in dataframe")


def process_etvk_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    insert_at = df.columns.get_loc("event_name")
    for col in ["kernel_name", "operator_name", "args", "output_size", "operator_id"]:
        df.insert(insert_at, col, None)
        insert_at += 1

    for idx in df.index:
        event_name = df.at[idx, "event_name"]
        if not isinstance(event_name, str):
            continue

        try:
            parsed = json.loads(event_name)
            df.at[idx, "kernel_name"] = parsed.get("kernel_name")
            df.at[idx, "operator_id"] = parsed.get("operator_id")
            if parsed.get("kernel_name") == "ETVK_BARRIER":
                df.at[idx, "operator_name"] = "ETVK_BARRIER"
                continue

            operator_info = parsed.get("operator", None)
            if operator_info is None:
                continue

            if Q8Conv2dOperatorInfoXNN.matches(operator_info):
                info = Q8Conv2dOperatorInfoXNN(operator_info)
            elif Q8Conv2dOperatorInfo.matches(operator_info):
                info = Q8Conv2dOperatorInfo(operator_info)
            else:
                info = OperatorInfo(operator_info)
            df.at[idx, "operator_name"] = info.display_name()
            df.at[idx, "args"] = info.args_str()
            df.at[idx, "output_size"] = to_str_remove_spaces(info.output_size)
        except json.JSONDecodeError:
            df.at[idx, "operator_name"] = event_name

    return df


def load_etdump_into_df(
    etdump_path: str,
    source_time_scale: str,
    target_time_scale: str,
) -> pd.DataFrame:
    inspector = Inspector(
        etdump_path=etdump_path,
        etrecord=None,
        debug_buffer_path=None,
        source_time_scale=TimeScale(source_time_scale),
        target_time_scale=TimeScale(target_time_scale),
    )

    df = inspector._prepare_dataframe(
        include_units=True, include_delegate_debug_data=True
    )
    df = process_etvk_dataframe(df)
    return df


def load_etdump_llm(
    etdump_path: str,
    target_time_scale: str = "ms",
) -> dict:
    """Load ETDump and separate into prefill/decode stages for LLM profiling.

    Uses the low-level deserializer to preserve per-forward-pass block
    granularity. The Inspector API merges all "Execute" blocks, losing the
    prefill/decode distinction.

    Returns a dict with keys "prefill" and "decode", each containing a list of
    (block_index, events) tuples. Events have start_time/end_time in the
    target time scale.
    """
    from executorch.devtools.etdump.serialize import deserialize_from_etdump_flatcc

    scale_factors = {"ns": 1, "us": 1e3, "ms": 1e6, "s": 1e9}
    divisor = scale_factors.get(target_time_scale, 1e6)

    with open(etdump_path, "rb") as f:
        data = f.read()

    etdump = deserialize_from_etdump_flatcc(data)

    # Find forward pass blocks: large Execute blocks with many profile events
    # (small blocks are loading/setup overhead)
    forward_blocks = []
    for i, rd in enumerate(etdump.run_data):
        if rd.events and len(rd.events) > 100:
            events = [e.profile_event for e in rd.events if e.profile_event]
            if events:
                forward_blocks.append((i, events))

    if not forward_blocks:
        raise ValueError("No forward pass blocks found in ETDump")

    # First large block = prefill, rest = decode
    return {
        "prefill": [forward_blocks[0]],
        "decode": forward_blocks[1:],
        "divisor": divisor,
        "time_unit": target_time_scale,
    }


def _aggregate_llm_events(blocks, divisor):
    """Aggregate profile events across blocks into per-op stats."""
    from collections import defaultdict

    by_op = defaultdict(lambda: {"count": 0, "total": 0.0, "times": []})
    total_wall = 0.0

    for _, events in blocks:
        wall = (
            max(e.end_time for e in events) - min(e.start_time for e in events)
        ) / divisor
        total_wall += wall
        for e in events:
            name = e.name or "<unnamed>"
            dur = (e.end_time - e.start_time) / divisor
            entry = by_op[name]
            entry["count"] += 1
            entry["total"] += dur
            entry["times"].append(dur)

    return by_op, total_wall


def print_llm_profiling(llm_data: dict, top_n: int = 20) -> None:
    """Print LLM profiling results with prefill/decode separation."""
    unit = llm_data["time_unit"]
    divisor = llm_data["divisor"]

    def _print_stage(stage_name, blocks, num_steps=None):
        by_op, total_wall = _aggregate_llm_events(blocks, divisor)
        total_op_time = sum(v["total"] for v in by_op.values())

        step_str = f" ({num_steps} steps)" if num_steps else ""
        print(f"\n{'=' * 78}")
        print(f"{stage_name}{step_str}")
        print(f"{'=' * 78}")

        if num_steps and num_steps > 1:
            print(f"  Avg wall time per step: {total_wall / num_steps:.4f} {unit}")
            print(f"  Avg op time per step:   {total_op_time / num_steps:.4f} {unit}")
        else:
            print(f"  Wall time:    {total_wall:.4f} {unit}")
            print(f"  Sum op time:  {total_op_time:.4f} {unit}")
        print()

        sorted_ops = sorted(by_op.items(), key=lambda x: -x[1]["total"])[:top_n]
        n = num_steps or 1

        print(f"  {'Op Name':<48} {'Count':>6} {'Total':>10} {'%':>6} {'Avg':>10}")
        print(f"  {'-' * 82}")
        for name, stats in sorted_ops:
            count = stats["count"] // n
            total = stats["total"] / n
            pct = stats["total"] / total_op_time * 100 if total_op_time > 0 else 0
            avg = stats["total"] / stats["count"] if stats["count"] > 0 else 0
            print(
                f"  {name:<48} {count:>6} {total:>8.4f}{unit} {pct:>5.1f}% {avg:>8.4f}{unit}"
            )

    prefill_blocks = llm_data["prefill"]
    decode_blocks = llm_data["decode"]

    _print_stage("PREFILL", prefill_blocks)

    if decode_blocks:
        _print_stage("DECODE", decode_blocks, num_steps=len(decode_blocks))

    # Summary
    if decode_blocks:
        _, prefill_wall = _aggregate_llm_events(prefill_blocks, divisor)
        _, decode_wall = _aggregate_llm_events(decode_blocks, divisor)
        avg_decode_wall = decode_wall / len(decode_blocks) if decode_blocks else 0

        print(f"\n{'=' * 78}")
        print("SUMMARY")
        print(f"{'=' * 78}")
        print(f"  {'Stage':<15} {'Wall Time':>12} {'Steps':>8}")
        print(f"  {'-' * 37}")
        print(f"  {'Prefill':<15} {prefill_wall:>10.4f}{unit} {1:>8}")
        print(
            f"  {'Decode (avg)':<15} {avg_decode_wall:>10.4f}{unit} {len(decode_blocks):>8}"
        )
        if avg_decode_wall > 0:
            print(f"\n  Prefill / Decode ratio: {prefill_wall / avg_decode_wall:.2f}x")


def print_df(
    df: pd.DataFrame,
    csv_path: Optional[str] = None,
    extra_exclude: Optional[List[str]] = None,
) -> None:
    columns_to_exclude = [
        "event_block_name",
        "event_name",
        "is_delegated_op",
        "delegate_backend_name",
        "start_time",
        "operator_id",
        "op_types",
    ]

    if extra_exclude:
        columns_to_exclude.extend(extra_exclude)

    column_patterns_to_exclude = ["p10", "p50", "min", "max"]
    for col in df.columns:
        for pattern in column_patterns_to_exclude:
            if pattern in col.lower():
                columns_to_exclude.append(col)

    columns_to_drop = [col for col in columns_to_exclude if col in df.columns]
    filtered_df = df.drop(columns=columns_to_drop)

    if csv_path is not None:
        filtered_df.to_csv(csv_path, index=False)
    else:
        display_or_print_df(filtered_df, sys.stdout)


def get_method_execute_time(df: pd.DataFrame, primary_time_col: str = "p90") -> float:
    time_col = get_time_column(df, primary_time_col)
    method_execute_rows = df[df["event_name"] == "Method::execute"]
    if method_execute_rows.empty:
        raise ValueError("Could not find row with event_name == 'Method::execute'")
    return method_execute_rows.iloc[0][time_col]


def filter_rows(df: pd.DataFrame, column: str, pattern: str) -> pd.DataFrame:
    if column not in df.columns:
        raise ValueError(
            f"Column '{column}' not found in DataFrame. "
            f"Available columns: {list(df.columns)}"
        )
    mask = df[column].astype(str).str.contains(pattern, case=False, na=False)
    return df[mask]


def sort_df_by_time(
    df: pd.DataFrame,
    primary_time_col: str = "p90",
    ascending: bool = False,
) -> pd.DataFrame:
    time_col = get_time_column(df, primary_time_col)
    return df.sort_values(by=time_col, ascending=ascending, na_position="last")


def sort_df_by_name_and_time(
    df: pd.DataFrame,
    primary_time_col: str = "p90",
    ascending: bool = False,
) -> pd.DataFrame:
    time_col = get_time_column(df, primary_time_col)
    max_time_per_operator_name = df.groupby("operator_name")[time_col].max()
    max_time_per_operator_id = df.groupby("operator_id")[time_col].max()

    df = df.copy()
    df["_operator_name_max_time"] = df["operator_name"].map(max_time_per_operator_name)
    df["_operator_id_max_time"] = df["operator_id"].map(max_time_per_operator_id)

    sorted_df = df.sort_values(
        by=["_operator_name_max_time", "_operator_id_max_time", time_col],
        ascending=[ascending, ascending, ascending],
        na_position="last",
    )
    return sorted_df.drop(columns=["_operator_name_max_time", "_operator_id_max_time"])


def print_total_time_per_operator_name(
    df: pd.DataFrame, primary_time_col: str = "p90"
) -> None:
    time_col = get_time_column(df, primary_time_col)
    valid_rows = df[df["operator_name"].notna()]
    time_per_operator = valid_rows.groupby("operator_name")[time_col].sum()
    time_per_operator = time_per_operator.sort_values(ascending=False)
    result_df = time_per_operator.reset_index()
    result_df.columns = ["operator_name", f"total {time_col}"]
    display_or_print_df(result_df, sys.stdout)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--etdump_path",
        required=True,
        help="Path to ETDump file to analyse.",
    )
    parser.add_argument(
        "--source_time_scale",
        type=str,
        choices=[ts.value for ts in TimeScale],
        help="Enter the source time scale (ns, us, ms, s, cycles)",
        default=TimeScale.NS.value,
    )
    parser.add_argument(
        "--target_time_scale",
        type=str,
        choices=[ts.value for ts in TimeScale],
        help="Enter the target time scale (ns, us, ms, s, cycles)",
        default=TimeScale.MS.value,
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=[m.value for m in Mode],
        help="Select the mode of operation.",
        default=Mode.PRINT.value,
    )
    parser.add_argument(
        "--primary_time_col",
        type=str,
        help="Primary time column to use (e.g., p90, p50, avg).",
        default="p90",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        help="Path to output CSV file.",
        default=None,
    )

    parser.add_argument(
        "--top",
        type=int,
        default=20,
        help="Number of top ops to show in LLM mode.",
    )

    args = parser.parse_args()

    if args.mode == Mode.LLM.value:
        llm_data = load_etdump_llm(args.etdump_path, args.target_time_scale)
        print_llm_profiling(llm_data, top_n=args.top)
        return

    df = load_etdump_into_df(
        args.etdump_path,
        args.source_time_scale,
        args.target_time_scale,
    )

    if args.mode == Mode.PRINT.value:
        print_df(df, csv_path=args.output_csv)
    elif args.mode == Mode.DEBUG.value:
        df = sort_df_by_name_and_time(df, args.primary_time_col)
        print_df(df, csv_path=args.output_csv)
    elif args.mode == Mode.INTERACTIVE.value:
        print("Starting interactive Python shell...")
        print("Available variables:")
        print("  df   - Main DataFrame with profiling data")
        print("  args - Command line arguments")
        print("  pd   - pandas module")
        print("\nAvailable functions:")
        print("  sort_df_by_time(df, primary_time_col='p90', ascending=False)")
        print("  sort_df_by_name_and_time(df, primary_time_col='p90', ascending=False)")
        print("  filter_rows(df, column, pattern)")
        print("  print_df(df, csv_path=None, extra_exclude=None)")
        print("  print_total_time_per_operator_name(df, primary_time_col='p90')")
        print("  get_method_execute_time(df, primary_time_col='p90')")
        print("  get_time_column(df, primary_time_col)")
        print()

        namespace = {
            "df": df,
            "args": args,
            "pd": pd,
            "sort_df_by_time": sort_df_by_time,
            "sort_df_by_name_and_time": sort_df_by_name_and_time,
            "filter_rows": filter_rows,
            "print_df": print_df,
            "print_total_time_per_operator_name": print_total_time_per_operator_name,
            "get_method_execute_time": get_method_execute_time,
            "get_time_column": get_time_column,
            "TimeScale": TimeScale,
        }

        try:
            from IPython import embed

            embed(colors="neutral", user_ns=namespace)
        except ImportError:
            import readline  # noqa: F401

            code.interact(local=namespace)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
