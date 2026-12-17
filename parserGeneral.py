import csv
import sys
import time
from pathlib import Path

import pandas as pd


class FortiGateParser:
    """
    FortiGate Raw Log Parser

    Responsibilities:
    - Read raw FortiGate logs
    - Parse key=value pairs
    - Build a DataFrame
    - Validate parsing
    - Export Parquet (official format)
    - Export Excel (human inspection)

    No data transformation is performed here.
    """

    def __init__(self, input_file, base_dir=".", export_excel=True):

        self.input_file = Path(input_file)
        self.export_excel = export_excel

        base_dir = Path(base_dir)
        self.data_dir = base_dir / "data"
        self.exports_dir = base_dir / "exports"
        self.reports_dir = base_dir / "reports"

        self.df = None

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------
    # Parse one FortiGate log line
    # -------------------------------------------------------

    @staticmethod
    def parse_line(fields):

        record = {}

        for field in fields:

            field = field.strip()

            if not field:
                continue

            if field.startswith('"') and field.endswith('"'):
                field = field[1:-1]

            field = field.replace('""', '"')

            if "=" not in field:
                continue

            key, value = field.split("=", 1)

            record[key] = value.strip('"')

        return record

    # -------------------------------------------------------
    # Read file
    # -------------------------------------------------------

    def load(self):

        if not self.input_file.exists():
            raise FileNotFoundError(
                f"Input file not found:\n{self.input_file.resolve()}"
            )

        size_mb = self.input_file.stat().st_size / 1024**2

        print("=" * 70)
        print("FORTIGATE PARSER")
        print("=" * 70)

        print(f"Input file : {self.input_file.name}")
        print(f"File size  : {size_mb:.2f} MB\n")

        rows = []

        total_fields = 0
        min_fields = float("inf")
        max_fields = 0
        empty_lines = 0

        start = time.time()

        with open(
            self.input_file,
            "r",
            encoding="utf-8",
            errors="replace"
        ) as f:

            reader = csv.reader(f)

            for i, fields in enumerate(reader, start=1):

                if not fields:
                    empty_lines += 1
                    continue

                record = self.parse_line(fields)

                rows.append(record)

                field_count = len(record)

                total_fields += field_count

                min_fields = min(min_fields, field_count)
                max_fields = max(max_fields, field_count)

                if i % 20000 == 0:
                    print(f"Processed {i:,} lines")

        elapsed = time.time() - start

        self.df = pd.DataFrame(rows)

        self.stats = {

            "rows": len(self.df),

            "columns": len(self.df.columns),

            "duplicates": self.df.duplicated().sum(),

            "empty_lines": empty_lines,

            "avg_fields": total_fields / len(rows) if rows else 0,

            "min_fields": min_fields if rows else 0,

            "max_fields": max_fields,

            "parsing_time": elapsed,

            "memory": self.df.memory_usage(deep=True).sum() / 1024**2
        }

    # -------------------------------------------------------
    # Export
    # -------------------------------------------------------

    def save(self):

        name = self.input_file.stem

        parquet_file = self.data_dir / f"{name}.parquet"

        self.df.to_parquet(parquet_file, index=False)

        print(f"\n✓ Parquet : {parquet_file}")

        if self.export_excel:

            excel_file = self.exports_dir / f"{name}.xlsx"

            with pd.ExcelWriter(
                excel_file,
                engine="xlsxwriter",
                engine_kwargs={
                    "options": {
                        "strings_to_urls": False
                    }
                }
            ) as writer:

                self.df.to_excel(writer, index=False)

            print(f"✓ Excel    : {excel_file}")

    # -------------------------------------------------------
    # Report
    # -------------------------------------------------------

    def _build_report_lines(self):

        lines = []

        lines.append("=" * 70)
        lines.append("PARSER REPORT")
        lines.append("=" * 70)

        lines.append(f"Source file       : {self.input_file.name}")
        lines.append(f"Rows              : {self.stats['rows']:,}")
        lines.append(f"Columns           : {self.stats['columns']}")
        lines.append(f"Duplicates        : {self.stats['duplicates']}")
        lines.append(f"Empty lines       : {self.stats['empty_lines']}")
        lines.append(f"Average fields    : {self.stats['avg_fields']:.1f}")
        lines.append(f"Min fields        : {self.stats['min_fields']}")
        lines.append(f"Max fields        : {self.stats['max_fields']}")
        lines.append(f"Memory            : {self.stats['memory']:.2f} MB")
        lines.append(f"Parsing time      : {self.stats['parsing_time']:.2f} s")

        lines.append("\nAll columns")
        for col in self.df.columns:
            lines.append(f" - {col}")

        lines.append("=" * 70)

        return lines

    def report(self):

        lines = self._build_report_lines()

        # Affichage console (version abrégée : 15 premières colonnes)
        for line in lines[:-2]:
            print(line)
        print(f"... ({len(self.df.columns)} columns total)")
        print(lines[-1])

        # Persistance dans reports/ (version complète)
        name = self.input_file.stem
        report_file = self.reports_dir / f"{name}_report.txt"
        report_file.write_text("\n".join(lines), encoding="utf-8")
        print(f"\n✓ Report   : {report_file}")

    # -------------------------------------------------------

    def run(self):

        self.load()

        self.save()

        self.report()


if __name__ == "__main__":

    try:

        parser = FortiGateParser(
            input_file="RawData2/Logs_Traffic2",
            base_dir=".",
            export_excel=True
        )

        parser.run()

    except Exception as e:

        print("\nERROR")
        print(e)

        sys.exit(1)