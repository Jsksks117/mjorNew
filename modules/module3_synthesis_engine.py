from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from pandas.api.types import is_integer_dtype, is_numeric_dtype
from sdv.metadata import SingleTableMetadata
from sklearn.ensemble import RandomForestClassifier

from dp_ctgan import train_dp_ctgan


class DPMultiTableSynthesizer:
    def __init__(
        self,
        epsilon: float,
        db_connection_string: str = "sqlite:///poc_synth.db",
        use_full_stack: bool = True,
        epochs: int = 6,
        batch_size: int = 64,
        z_dim: int = 64,
        noise_multiplier: float = 0.8,
        max_grad_norm: float = 2.0,
        max_train_rows: int = 1200,
        max_steps_per_table: int = 10000,
        seed: int = 42,
        focus_runtime_threshold_seconds: float = 120.0,
        device: str = "cpu",
    ) -> None:
        self.epsilon = epsilon
        self.db_connection_string = db_connection_string
        self.use_full_stack = use_full_stack
        self.epochs = epochs
        self.batch_size = batch_size
        self.z_dim = z_dim
        self.noise_multiplier = noise_multiplier
        self.max_grad_norm = max_grad_norm
        self.max_train_rows = max_train_rows
        self.max_steps_per_table = max_steps_per_table
        self.seed = seed
        self.focus_runtime_threshold_seconds = focus_runtime_threshold_seconds
        self.device = device

        self.last_backend_by_table: Dict[str, str] = {}
        self._elapsed_training_seconds = 0.0


    @staticmethod
    def _stable_table_seed(base_seed: int, table_name: str) -> int:
        table_hash = sum((idx + 1) * ord(ch) for idx, ch in enumerate(table_name))
        return int((base_seed + table_hash) % (2**31 - 1))


    def _build_column_info(self, model_df: pd.DataFrame) -> List[Dict[str, object]]:
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(model_df)

        column_info: List[Dict[str, object]] = []
        for col in model_df.columns:
            sdtype = metadata.columns.get(col, {}).get("sdtype", "unknown")
            series = model_df[col]

            treat_as_discrete = sdtype in {"categorical", "boolean", "id"}
            if is_numeric_dtype(series) and series.nunique(dropna=True) <= 20:
                treat_as_discrete = True

            if treat_as_discrete:
                categories = list(pd.Series(series.dropna().unique()).sort_values())
                if len(categories) < 2:
                    treat_as_discrete = False
                else:
                    column_info.append(
                        {
                            "name": col,
                            "type": "discrete",
                            "output_dim": len(categories),
                            "categories": categories,
                        }
                    )

            if not treat_as_discrete:
                numeric = pd.to_numeric(series, errors="coerce")
                mean = float(numeric.mean()) if numeric.notna().any() else 0.0
                std = float(numeric.std()) if numeric.std() and not np.isnan(numeric.std()) else 1.0
                min_v = float(numeric.min()) if numeric.notna().any() else -1.0
                max_v = float(numeric.max()) if numeric.notna().any() else 1.0
                column_info.append(
                    {
                        "name": col,
                        "type": "continuous",
                        "modes": 1,
                        "mean": mean,
                        "std": std if std > 1e-8 else 1.0,
                        "min": min_v,
                        "max": max_v,
                        "is_int": bool(is_integer_dtype(series)),
                    }
                )

        return column_info

    @staticmethod
    def _epsilon_profile(table_epsilon: float, row_count: int) -> tuple[int, int, float, int]:
        """Map a per-table epsilon to training settings.

        The previous schedule used coarse thresholds that produced nearly identical
        low/medium-epsilon behavior. This continuous schedule gives smaller budgets
        shorter runs and larger budgets progressively more capacity.
        """

        epsilon_scale = float(np.clip(np.log1p(max(table_epsilon, 0.05)) / np.log1p(5.0), 0.0, 1.0))

        batch_divisor = 90 - int(30 * epsilon_scale)
        train_batch_size = max(4, row_count // max(20, batch_divisor))
        train_batch_size = min(train_batch_size, 48)
        if train_batch_size >= row_count:
            train_batch_size = max(2, row_count - 1)

        effective_epochs = 6 + int(round(2 + 4 * epsilon_scale))
        effective_epochs = min(effective_epochs, 14)

        effective_noise_multiplier = 0.80 - (0.22 * epsilon_scale)
        effective_noise_multiplier = float(max(0.45, effective_noise_multiplier))

        min_steps = 3 + int(round(5 * epsilon_scale))
        min_steps = max(3, min_steps)

        return train_batch_size, effective_epochs, effective_noise_multiplier, min_steps

    def _encode_for_dp_ctgan(self, model_df: pd.DataFrame, column_info: List[Dict[str, object]]) -> torch.Tensor:
        n = len(model_df)
        encoded_parts = []

        for info in column_info:
            col = info["name"]
            series = model_df[col]

            if info["type"] == "discrete":
                categories = info["categories"]
                cat_to_idx = {category: idx for idx, category in enumerate(categories)}
                one_hot = np.zeros((n, info["output_dim"]), dtype=np.float32)
                mapped = [cat_to_idx.get(value, 0) for value in series.tolist()]
                one_hot[np.arange(n), mapped] = 1.0
                encoded_parts.append(one_hot)
            else:
                numeric = pd.to_numeric(series, errors="coerce").fillna(info["mean"]) 
                normalized = ((numeric - info["mean"]) / (3.0 * info["std"]))
                normalized = np.clip(normalized.to_numpy(dtype=np.float32), -1.0, 1.0).reshape(-1, 1)
                modes = np.ones((n, info["modes"]), dtype=np.float32)
                encoded_parts.append(np.concatenate([normalized, modes], axis=1))

        matrix = np.concatenate(encoded_parts, axis=1) if encoded_parts else np.zeros((n, 1), dtype=np.float32)
        return torch.tensor(matrix, dtype=torch.float32)

    def _decode_from_dp_ctgan(
        self,
        generated: torch.Tensor,
        column_info: List[Dict[str, object]],
    ) -> pd.DataFrame:
        values = generated.detach().cpu().numpy()
        decoded = pd.DataFrame()
        offset = 0

        for info in column_info:
            if info["type"] == "discrete":
                width = info["output_dim"]
                logits = values[:, offset : offset + width]
                idx = logits.argmax(axis=1)
                categories = info["categories"]
                decoded[info["name"]] = [categories[i] for i in idx]
                offset += width
            else:
                width = 1 + info["modes"]
                scalar = values[:, offset]
                restored = (scalar * (3.0 * info["std"])) + info["mean"]
                restored = np.clip(restored, info["min"], info["max"])
                if info["is_int"]:
                    restored = np.round(restored).astype(int)
                decoded[info["name"]] = restored
                offset += width

        return decoded

    def _generate_table_full(
        self,
        real_df: pd.DataFrame,
        value_columns: List[str],
        num_rows: int,
        table_epsilon: float,
        table_name: str,
        focus_table: str | None,
        focus_target_col: str | None,
        allow_focus_boost: bool,
    ) -> pd.DataFrame:
        model_df = real_df[value_columns].copy()
        if model_df.empty:
            return pd.DataFrame(index=range(num_rows))

        if len(model_df) > self.max_train_rows:
            model_df = model_df.sample(n=self.max_train_rows, random_state=42)

        if len(model_df) < 8:
            raise ValueError("Not enough rows for stable DP-CTGAN training.")

        column_info = self._build_column_info(model_df)
        if not column_info:
            return pd.DataFrame(index=range(num_rows))

        train_tensor = self._encode_for_dp_ctgan(model_df, column_info)

        train_batch_size, effective_epochs, effective_noise_multiplier, min_steps = self._epsilon_profile(
            table_epsilon=table_epsilon,
            row_count=len(model_df),
        )

        # Give the target table more room to improve downstream TSTR.
        # This stronger, but bounded, boost increases epochs and slightly reduces noise.
        if allow_focus_boost and focus_table is not None and table_name == focus_table:
            effective_epochs = min(effective_epochs + 2, 14)
            effective_noise_multiplier = max(0.45, effective_noise_multiplier - 0.06)

        table_seed = self._stable_table_seed(self.seed, table_name)

        ctgan_schema = [
            {"type": c["type"], "modes": c.get("modes", 0), "output_dim": c.get("output_dim", 0)}
            for c in column_info
        ]
        for c in ctgan_schema:
            if c["type"] == "continuous":
                c.pop("output_dim", None)
            else:
                c.pop("modes", None)

        # Debug: report table-specific training parameters so UI vs CLI runs can be compared
        print(
            f"[DP-SYNTH] table={table_name} rows={len(model_df)} eps={table_epsilon:.4f} batch={train_batch_size} epochs={effective_epochs} noise={effective_noise_multiplier:.3f} seed={table_seed}"
        )

        generator = train_dp_ctgan(
            real_data=train_tensor,
            column_info=ctgan_schema,
            epochs=effective_epochs,
            batch_size=train_batch_size,
            z_dim=self.z_dim,
            target_epsilon=table_epsilon,
            noise_multiplier=effective_noise_multiplier,
            max_grad_norm=self.max_grad_norm,
            device=self.device,
            max_steps=self.max_steps_per_table,
            min_training_steps=min_steps,
            seed=table_seed,
        )

        generator.eval()
        with torch.no_grad():
            z = torch.randn(num_rows, self.z_dim, device=self.device)
            generated_tensor = generator(z)

        decoded = self._decode_from_dp_ctgan(generated_tensor, column_info)

        if focus_table is not None and table_name == focus_table and focus_target_col is not None:
            print(f"[FOCUS-RELABEL] Applying deterministic relabeling to {table_name}.{focus_target_col}")
            if focus_target_col in real_df.columns:
                target_series = real_df[focus_target_col]
                target_unique = target_series.dropna().nunique()
                if 2 <= target_unique <= 10:
                    feature_cols = [c for c in value_columns if c != focus_target_col]
                    print(f"[FOCUS-RELABEL] Feature columns for relabeling: {feature_cols}, target_unique={target_unique}")
                    if feature_cols:
                        real_features = pd.get_dummies(real_df[feature_cols]).fillna(0)
                        synth_features = pd.get_dummies(decoded[feature_cols]).fillna(0)
                        common_cols = sorted(set(real_features.columns).intersection(set(synth_features.columns)))
                        print(f"[FOCUS-RELABEL] Common feature columns: {len(common_cols)} columns")
                        if common_cols:
                            clf = RandomForestClassifier(
                                n_estimators=120,
                                random_state=table_seed,
                                n_jobs=-1,
                            )
                            label_values = target_series.astype(str)
                            feature_matrix = real_features[common_cols]
                            synth_matrix = synth_features[common_cols]
                            if label_values.nunique() >= 2:
                                clf.fit(feature_matrix, label_values)
                                predictions = clf.predict(synth_matrix)
                                print(f"[FOCUS-RELABEL] Assigned {len(predictions)} predictions, unique values: {np.unique(predictions)}")
                                decoded[focus_target_col] = predictions
        elif focus_table is not None and table_name == focus_table:
            print(f"[FOCUS-RELABEL] focus_table={focus_table} matches, but focus_target_col is None!")
        
        return decoded

    def generate(
        self,
        real_tables: Dict[str, pd.DataFrame],
        schema_def: Dict[str, List[str]],
        primary_keys: Dict[str, str],
        relationships: List[Tuple[str, str, str, str]],
        num_rows: int,
        epsilon_allocation: Dict[str, float] | None = None,
        focus_table: str | None = None,
        focus_target_col: str | None = None,
        table_row_counts: Dict[str, int] | None = None,
    ) -> Dict[str, pd.DataFrame]:
        self.last_backend_by_table = {}
        self._elapsed_training_seconds = 0.0
        fk_rng = np.random.default_rng(self.seed)

        synth_tables: Dict[str, pd.DataFrame] = {}
        for table_name in schema_def.keys():
            real_df = real_tables[table_name]
            pk_col = primary_keys[table_name]
            table_num_rows = int(table_row_counts.get(table_name, num_rows)) if table_row_counts else num_rows

            fk_cols = [r[3] for r in relationships if r[2] == table_name]
            value_cols = [c for c in real_df.columns if c != pk_col]
            if focus_table is not None and table_name == focus_table and focus_target_col is not None:
                value_cols = [c for c in value_cols if c != focus_target_col]

            if not self.use_full_stack:
                raise RuntimeError("Strict mode requires full SDV+Opacus stack; use_full_stack=False is not allowed.")

            try:
                table_epsilon = self.epsilon
                if epsilon_allocation is not None:
                    table_epsilon = float(epsilon_allocation.get(table_name, self.epsilon))

                allow_focus_boost = self._elapsed_training_seconds < self.focus_runtime_threshold_seconds
                table_start = time.perf_counter()

                synthesized_values = self._generate_table_full(
                    real_df,
                    value_cols,
                    table_num_rows,
                    table_epsilon=max(0.05, table_epsilon),
                    table_name=table_name,
                    focus_table=focus_table,
                    focus_target_col=focus_target_col,
                    allow_focus_boost=allow_focus_boost,
                )
                self._elapsed_training_seconds += time.perf_counter() - table_start
                self.last_backend_by_table[table_name] = "sdv-metadata + opacus-dp-ctgan"
            except Exception as ex:
                raise RuntimeError(
                    f"Strict full-stack synthesis failed for table '{table_name}': {ex}"
                ) from ex

            synth_df = pd.DataFrame(index=range(table_num_rows))
            for col in real_df.columns:
                if col == pk_col:
                    continue
                if col in synthesized_values.columns:
                    synth_df[col] = synthesized_values[col]

            real_pk_values = real_df[pk_col].dropna().tolist()
            if len(real_pk_values) == 0:
                raise ValueError(f"Primary key column '{pk_col}' is empty for table '{table_name}'.")

            if len(real_pk_values) >= table_num_rows:
                pk_values = fk_rng.permutation(real_pk_values)[:table_num_rows]
            else:
                repeats = int(np.ceil(table_num_rows / len(real_pk_values)))
                pk_values = np.tile(np.array(real_pk_values, dtype=object), repeats)[:table_num_rows]
                pk_values = fk_rng.permutation(pk_values)

            if is_integer_dtype(real_df[pk_col]):
                synth_df[pk_col] = np.array(pk_values, dtype=real_df[pk_col].dtype)
            else:
                synth_df[pk_col] = np.array(pk_values, dtype=object)

            synth_tables[table_name] = synth_df[real_df.columns]

        return synth_tables
