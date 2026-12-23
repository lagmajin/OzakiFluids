# 研究引き継ぎ: Ozaki スキームと GPU 流体・衝突演算

## 1. 目的とスコープ

本フォルダは、Ozaki I/II 型の整数（CRT / 固定小数点）演算を GPU で使い、D3Q19 LBM の衝突と一部の浮動小数点集計を高速化・厳密化する研究の作業場である。対象は以下を含む。

- D3Q19 MRT / BGK 衝突の Ozaki I・II、INT8 Tensor Core、INT64 厳密集計
- 3D Taylor–Green 渦の時間積分（Heun / AB2 / 対称性圧縮 Q）
- 非対称障害物付き 3D ダクト（AA 配置、FP32/FP16/FP64/INT8）
- BF16 / FP16 の Tensor Core による片側分割
- 整数行列の CRT 復元（Ozaki II 型）の正しさ確認

密行列の一般 DGEMM や任意指数の LBM 全体再現ではない。研究用の限定実装である。

## 2. 環境

- GPU: RTX 4070 Ti（sm_89）
- CUDA: 13.2、Visual Studio 18 Community x64、`nvcc -O3 -arch=sm_89`
- 検証: Julia（`check*.jl`, `stages.jl` など）。この環境では Julia が PATH にないため、比較は `compare_bins.py`（Python のみ）で代替できる。Julia のバージョン依存は各 .md の再現手順を参照。
- 測定はすべて RTX 4070 Ti。6 歩予熱後に初期化し直し、初期化・診断・出力を除いて GPU 同期まで計時。試行順は交替、中央値（試行数は研究ごとに異なる）。クロックと他負荷は固定していない。

## 3. 現在の状態

- 最新コミット: `ed90f76`「Add 2-term TC modes and 2/3/4 term comparison」（2→4 項）。4 項は `c5d0dbe`、範囲外検出は `58e2edf`、ドキュメントは `27a0586`。
- 成果物（.exe / .bin / .rgb / .mp4 / .log / .png）は `.gitignore` 対象。ソースと .md とチェックスクリプトのみ管理。
- 6 研究すべてに詳細 .md と生ログがある。OZAKI_SCHEME.md が索引、README.md が入口。

### 研究一覧

| # | 研究 | 主要ソース | 詳細 | 主な結論 |
|---|---|---|---|---|
| 1 | Ozaki II 型 CRT 検証 | `ozaki.cu` | README 冒頭 | n=64..1024 で不一致 0。1024 は 1.7479 ms と外れ値。FP64 入力と DGEMM は未検証 |
| 2 | 3D 周期渦 | `flow3.cu`, `flowab.cu`, `quotient.cuh` | `speed3.md` | AB2 は Heun の約 1.7–1.95 倍、Q は約 7–9 倍。AB2/Heun の速度 L2 差 8.08e−6、Q/AB2 8.61e−8。896³ 相当 Q 単独 70.58 ms/歩 |
| 3 | 非対称障害物ダクト（AA） | `duct.cu`, `duct64.cu` | `duct.md`, `tc64.md` | 方式 2/7/8 が約 6.4 ms/歩（H=224）。方式 8 は 0.2643% 差、平均密度偏差 2.77e−5。H=384 で 58.88 ms/歩 |
| 4 | MRT 衝突の Ozaki I/II と 2 法混合 | `mrt.cu`, `stages.cu` | `MRT.md`, `STAGES.md` | H=128: FP64 7.362 → Ozaki I 6.977 → 2 法 6.928 ms/歩。H=192: 24.540 → 23.099 → 23.828。方式 8 は 8.235 で遅い |
| 5 | 簡約した衝突行列の精度比較 | `precision.cu`, `precision_fair.cu` | `FAIR.md` | 384³: FP64 7.192、FP32 2 成分 8.072、FP64 2 成分 31.698、共有 30 ビット 10.607 ms/歩。精度は 1.18e−9 / 5.61e−15 / 4.67e−11 |
| 6 | BF16 / FP16 Tensor Core | `henrytc.cu`, `tcec.cu` | README 節 | 384³: FP64 6.97、BF16 19.21、FP16 13.13 ms/歩。2/3/4項 (H=64/1200): BF16 1.273e−7 / 1.915e−10 / 2.081e−11、FP16 3.481e−9 / 2.970e−11 / 2.967e−11。H=128/1200 全域照合: BF16 8.54e−8 / 1.44e−10 / 1.85e−11、FP16 1.82e−9 / 3.25e−11 / 3.25e−11。BF16 4項は OOR なしで FP16 3項と同等精度（H=64 で約1.22倍）。FP16 4項は OOR 不変・+0.07%。H=256/30は時間/fallback のみ（FP16 fallback 約3.954M）。範囲外は FP64 fallback と exit 7 |

STAGES.md の 4 段階比較（`stages.cu`）は MRT.md の固定条件で、H=128: FP64 簡約 7.398 → 整数状態 14 が 4.879、16 が 4.981 ms/歩。H=192: 24.750 → 16.481 / 16.910。14/16 は 17/18（整数 ALU のみ）と 1200 歩でビット一致。SASS では 11,13–16 に IMMA が 4 個ずつあり、17/18 にはない。約 1.5 倍の改善は整数状態と演算によるものと見られるが、Tensor Core 残す利点は示せなかった。

tc64.md の最終交互試験（768×256×256、50 歩×5）は方式 4 38.873 ms/歩（38.511–39.119）に対し方式 11 37.658（37.291–37.775）、約 1.032 倍 / 3.13% 減。H=64、1200 歩ではモード 11/12 が INT64 和とビット一致、範囲外 0、相違 0。

TC 分割項数 2→4 の比較（H=64、1200 歩、5 回中央値）: BF16 2 項（19）3.92 / 1.273e−7 / 0 / exit 0、3 項（15）4.92 / 1.915e−10 / 0 / 0、4 項（18）6.00 / 2.081e−11 / 0 / 0。FP16 2 項（19）2.68 / 3.481e−9 / 618,934 / exit 7、3 項（17）3.13 / 2.9697e−11 / 619,264 / 7、4 項（18）4.25 / 2.9675e−11 / 619,264 / 7。BF16 は 2→3 で約 665 倍、3→4 で約 9.2 倍精度。FP16 は 2→3 で大きく改善し、3→4 は 0.07% で頭打ち、OOR 不変。FP16 の誤差床は 3 項残差ではなく TC 集計/係数側にある可能性。時間は H=64 の参考値（クロック未固定）。

## 4. 再現（概要）

各 .md の「再現」節が正。共通の流れ:

```powershell
# ビルド（各研究の build*.cmd）
.\buildduct.cmd          # duct
.\buildmrt2.cmd          # MRT / stages（mrt2.exe, stages.exe）
.\buildprecision_fair.cmd# FAIR
.\build64.cmd            # tc64
.\buildhenrytc.cmd       # BF16
.\buildtcec.cmd          # FP16
```

Julia 検証は、対応する .bin 生成後に `julia check*.jl` などを実行。`OZAKI_SCHEME.md` の前提節に共通条件あり。H は 16 の倍数、歩数は偶数、出力は x 最速の Float32/Float64。最大格子はホスト側メモリを多く使う（duct の H=384 で約 2.53 GiB、tc64 の 768³ 相当で分布とマスクのみ約 7344 MiB）。

## 5. 既知の限界・注意

- 測定は単発〜少数試行で、クロック・負荷を固定していない。小差の順位（例: 6.977 vs 6.928）は保証しない。性能比較には固定クロックでの反復測定が必要。
- 方式 8（Ozaki II 8 法）は H=256 の 16 歩で 789 ms/歩に達し反復中止。H=256 の短時間測定は不安定な場合がある（tc64 方式 4 の 38.88–108.35 ms）。
- 範囲外セルは FP64 簡約へフォールバック（duct / tc64 / FAIR）。henrytc / tcec は固定倍率の範囲外を検出して FP64 へフォールバックし、該当セルがあれば終了コード 7 で棄却する（H=64、1200歩: BF16 fallback 0、FP16 非拡大 67,733,898、FP16 拡大 619,264）。フォールバック 0 は今回の全測定での話で、一般の分布で保証しない。
- 方式 11 は下位 13 ビット（−4096..4095）で法 256,255 を厳密復元。±32640 が区別できないため 14 ビットへの単純拡張は不可。
- FAIR 方式 18 は共有指数 30 ビット。小さい入力が埋もれる（例: (1, 2^-32)）、出力の相殺で相対誤差が増える。非有限入力の物理的復旧は保証しない。
- 最大格子の全場照合は未実施（duct H=384、tc64 768³ 相当、MRT H=256 など）。小格子の照合を大格子へ外挿しない。
- 3D 渦の Q は 2 軸同時の半周期移動で同じ速度になる場合限定。壁・障害物・非対称流入には使えない。1024³ 相当はメモリ不足で未実行。
- BF16/FP16 は MRT 衝突行列（FP16 で正確な係数）に適用した研究用実装で、一般の Henry Scheme / TCEC 全体ではない。分布と非線形部分は FP64。
- 新規性の証明ではない。3 率の組、8 量縮約、下位 2 法の組合せに同一公開事例は確認できていない。

## 6. 推奨する次作業（優先順）

1. 未コミットの README 追記と OZAKI_SCHEME.md を整理してコミット（履歴に研究索引を残す）。コミットは依頼があれば行う。
2. 主要な速度比較を固定クロック・同一試行順で再測定。特に MRT の 1 vs 7 vs 11、STAGES の 1 vs 14 vs 16、FAIR の 1 vs 16 vs 18。中央値と試行間ばらつきを残す。
3. 完了: henrytc / tcec に範囲外検出を追加し、FP64 フォールバックと終了コード 7 の棄却を実装。H=64、1200歩で BF16 は fallback 0（exit 0）、FP16 非拡大は 67,733,898（exit 7）、FP16 拡大は 619,264（exit 7）。次は範囲外の割合を減らす入力/方式の検討か、フォールバック許容の運用を決める。
4. H=256 / 768³ 相当で全場照合を実施。現状は小格子の照合のみ。
5. ozaki.cu の FP64 入力パスと完全な DGEMM 速度を検証。n=1024 の 1.7479 ms の外れ値原因を確認。
6. 14/16 の整数状態 + 衝突の 1.5 倍改善について、IMMA 残す/捨てるの比較を SASS と実測で詰める（17/18 との差の切り分け）。
7. 3D 渦の Q について、非対称初期条件や境界条件への拡張可否を検討。AB2 の安定限界を粘性数だけのチェックで判断しない。
8. 結果を論文/報告書向けに、測定条件（予熱、試行数、交替、除外範囲）を統一した表にまとめる。
9. 完了: TC 2/3/4 項を H=128/1200 で全域照合（BF16 8.54e−8 / 1.44e−10 / 1.85e−11、FP16 1.82e−9 / 3.25e−11 / 3.25e−11）、H=256/30 で時間/fallback を確認（FP16 fallback 約3.954M）。H=384 は double 19 成分で約25.9 GBとなり未実行。次は GitHub #1 の FP16 適応スケール（下限 2^−32 の範囲外をセル/warp 単位で緩和）、#5 の誤差予算による項数自動選択、#6 の4項目消失箇所の切り分け。FP16 は範囲外検査を分離し、退避を許す混合実験は別集計。

## 7. ファイルマップ（主要）

- 索引: `OZAKI_SCHEME.md`, `README.md`, `HANDOVER.md`
- 3D 渦: `speed3.md`, `flow3.cu`, `flowab.cu`, `quotient.cuh`, `run3.ps1`, `runab.ps1`, `runq.ps1`
- ダクト: `duct.md`, `tc64.md`, `duct.cu`, `duct64.cu`, `buildduct.cmd`, `build64.cmd`, `repeat.ps1`, `final64.ps1`, `longtc.ps1`
- MRT / 段階: `MRT.md`, `STAGES.md`, `mrt.cu`, `mrt.cuh`, `mrt2` 系ビルド, `stages.cu`, `stages.jl`, `checkmrt.jl`
- 精度比較: `FAIR.md`, `precision.cu`, `precision_fair.cu`, `precision_types.cuh`, `checkfair.jl`, `strictfair_check.jl`
- Tensor Core: `henrytc.cu`, `tcec.cu`, `henry_tc.cuh`, `tcec_tc.cuh`, `buildhenrytc.cmd`, `buildtcec.cmd`, `checkhenrytc.jl`, `checktcec.jl`
- 検証ユーティリティ: `verify.jl`, `accuracy.jl`, `tiles.jl`, `prune.jl`, `fluid.jl`, `fluidmg.jl`, `vortex.jl`, `adaptive*.jl`, `fp64.jl`, `gpu_fp64.jl`, `check64.jl`, `checkduct.jl`, `compareduct.jl`, `stats64.jl`, `compare_bins.py`
- ビルド/実行: 各 `build*.cmd`, `*.ps1`, `*.cmd`（`stages.cmd`, `strict.cmd`, `reuse.cmd` など）

## 8. 引き継ぎ時のチェックリスト

- [ ] 最新コミットと未コミット差分を確認（範囲外検出の追加後）
- [ ] 対象 GPU / CUDA / VS のバージョンを確認（RTX 4070 Ti、CUDA 13.2、sm_89）
- [ ] 空きメモリを確認（最大格子は主要配列の 1.3 倍 + 1 GiB 目安。duct 最大は約 2.53 GiB のホスト側）
- [ ] ビルドコマンドと .bin 生成、Julia 検証の順で再現
- [ ] 測定は予熱・初期化・診断・出力の除外条件と試行数を各 .md と照合
- [ ] 速度比較は同ビルド・同格子・同刻み・同方式の FP64 基準で読む
- [ ] フォールバック件数、範囲外、終了コード 7 の有無を確認
- [ ] 新規に数値を出す場合は、試行数・中央値/平均・ばらつき・再現コマンドを .md に追記
