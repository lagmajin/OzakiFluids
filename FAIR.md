# 衝突行列を簡約した精度比較

障害物あり D3Q19 MRT、流路条件は MRT.md と同じ。precision_fair.cu の方式1は FP64、16はFP32 2成分、17はFP64 2成分の補償、18はセル内19成分で共有指数30ビット。各方式は同じ factored 関数を使用し、分布保存と平衡分布はFP64。方式13〜15は前回の直接行列積。

RTX 4070 Ti、384×128×128、30歩、交互順5回中央値は方式1から順に 7.192、8.072、31.698、10.607 ms/歩。初期化・診断除外。192×64×64、1200歩後の速度相対L2差は順に 1.18e−9、5.61e−15、4.67e−11。方式16の暗黙FMA融合を無効にした別ビルドでは 5.80e−15。FMA以外の演算順も変化しうるため特定の最適化を原因と断定しない。明示的な fma は有効。これは同じビルドのFP64方式1との比較。

方式18は非有限値または共有スケールがゼロ・非有限の場合、FP64簡約へフォールバック。Double-Singleは入力の指数範囲がFP32を超える場合や非正規値、オーバーフロー、誤差なし変換の丸め条件に注意。共有指数で小さい入力が埋もれる例は (1,2^-32) で、30ビット量子化後の後者はゼロになる。出力の相殺により相対誤差も増える。非有限入力は全ソルバーの物理的な復旧を保証しない。

各流体セルの分布19個を8バイトずつ読み書きする論理量は304バイト。マスクやキャッシュ、レジスタ退避を含まない。Nsight Compute の dram__bytes_read.sum と dram__bytes_write.sum は ERR_NVGPUCTRPERM で取得不可。実測帯域は未取得。

実行例
```powershell
.\buildprecision_fair.cmd
.\fair_bench.ps1 | Tee-Object fair_bench.txt
foreach($m in 1,16,17,18){.\precision_fair.exe 64 1200 $m 1 "fair$m.bin"}
julia checkfair.jl
.\buildfair_strict.cmd
foreach($m in 1,16,17,18){.\precision_fair_strict.exe 64 1200 $m 1 "strictfair$m.bin"}
julia strictfair_check.jl
```
