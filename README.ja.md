# NatuRust

**Natural Breast Motion Physics in Rust**

NatuRustは、るーさんの [NatuPy](https://github.com/mino-minomushi/NatuPy) をRustに移植したものです。有限変形FEMによる解析結果をもとに、
3Dアバターの自然な胸部揺動を軽量な数式で再現します。Rust、Python（パッケージ `naturust`）、コマンドのどれからでも使えます。

![NatuRust：曲面のメッシュと計算した19点。色は立ったときからのずれ](docs/banner-naturust.png)

胸郭の動きを入れると、胸の表面19点のずれが返ります。1ステップはApple M2で約3 µsです。大人の体だけを対象にしています。

[English](README.md) · **[NatuRustの使い方](docs/RUST.ja.md)** · [モデルの使い方（座標と骨）](docs/USAGE.ja.md) · [式の説明（英語）](docs/MODEL.md) · **[論文（PDF）](paper/NatuPy_paper_ja.pdf)**（[英語版](paper/NatuPy_paper_en.pdf)）

![成人モデル100人分の左右200メッシュが10×10のグリッドで同時に動く様子](docs/naturust-100-people.gif)

*100人のモデルは、サイズ、装着条件、動きの位相が異なります。各メッシュの表面は、計算した19点をもとに補間しています。*

- **式と係数はNatuPyと同じで、約200倍速い。** 結果は1e-9 mm以内で一致します
- 片側100 mLから**最大984.55 mL**までの9サイズ × 4条件（`none` なし、`bra` ブラ、`sports` スポブラ、`bikini` ビキニ）
- 揺れをもっと強くするパラメータ（柔らかさ `softness`、減衰 `damping`）付き
- 1コマずつ順に計算するので、再生しながら使える
- 多人数や多コマをまとめて扱える：`run()`、メッシュの頂点へ配分する `VertexMap`、群衆デモ、メッシュのビューア

> **試験版（0.1.0）です。** 比べた相手はFEMで、**人で測った値ではありません**。
> 医療の判断や、衣類の性能の根拠には使わないでください。

## 入れ方

CPython 3.9 以上で [`naturust` を PyPI からインストール](https://pypi.org/project/naturust/)できます。

```bash
python -m pip install naturust
```

`SwayModel.run()` や `VertexMap` を使う場合は `python -m pip install 'naturust[numpy]'` を実行してください。PyPI では Linux x86-64（glibc 2.28 以上）と Windows x86-64 向けに wheel を配布します。macOS などでソース配布物からビルドする場合や、このリポジトリからインストールする場合は [Rust](https://rustup.rs) 1.85 以上が必要です。

このリポジトリからインストールする場合は、以下を実行してください。

```bash
git clone https://github.com/takurot/NatuRust
cd NatuRust
python3 -m venv .venv
. .venv/bin/activate
pip install "./crates/naturust-py[numpy]"
```

## 使い方

```python
from naturust import SwayModel, drive_from_poses

drives = drive_from_poses(positions, rotations, fps=60, loop=True)   # 胸郭のアニメーション
model = SwayModel(400, "sports", adult=True, side="L")
for d in drives:
    moved = model.step(1 / 60, d, arm=0.0)      # 単位は m、胸郭に固定した座標
    print(moved["N3"])                          # 先端の（左, 上, 前）
```

NatuPy向けに書いたコードは、`import naturust as natupy` とすれば動きます。Rustから使う方法と、`run()`、`VertexMap` は
**[docs/RUST.ja.md](docs/RUST.ja.md)** にまとめています。`python tools/with_naturust.py examples/character.py` で、胸の骨から頂点を動かすまでの
全部の例が動きます。座標のそろえ方（Blender・Unity・Unreal・glTF）、骨の向きの直し方、困ったときの対処は、
[docs/USAGE.ja.md](docs/USAGE.ja.md) にあります。コマンドではCSVを入れてCSVを受け取ります。

```bash
cargo run --release -p naturust-cli -- validation/run_unseen.csv --volume 400 --condition bra --adult -o out.csv
```

動きを目で見るには、1ファイルのページを書き出してブラウザで開きます（`--people` は1〜120、既定は64人）。

```bash
python tools/mesh_viewer.py --adult -o mesh.html
```

実験用の比較ビューアは、2画面の時刻と視点を同期します。合成の歩行・走行・停止・旋回や、
アーカイブの走行・ダンスとFEMランドマークを比較できます。`--people 100` で群衆表示を追加します。

```bash
python tools/mesh_viewer.py --adult --compare -o comparison.html
```

`--experimental-v2` を加えると、同じ胸郭ドライブと表面補間で実験版 V2 を比較できます。
[ボディプロファイル API](docs/REALISM_PROFILE.md) では、連続体積と左右別の入力を扱えます。
評価結果とリリース条件は [リアリティ評価仕様](docs/REALISM_SPEC.md) を参照してください。

### 入力

| 値 | 意味 |
|---|---|
| `drive[0:3]` | 重力 − 胸郭の加速度（m/s²）。立って止まっていれば `(0, -9.80665, 0)` |
| `drive[3:6]` | 回る速さ（rad/s） |
| `drive[6:9]` | 回る速さの変化（rad/s²） |
| `arm` | 腕の振り（−1〜1）。`arm_swing(左の角度, 右の角度)` で上腕の角度から作れる |

どれも胸郭に固定した座標で、x=体の左、y=上、z=前です。原点は体の中心線上に置き、立ったときの先端が `model.rest["N3"]` に来るように合わせます。
左右それぞれに1つずつ作り、別の動きに移るときは `reset()` を呼びます。
入力には加速度が入るため、計測した動きは先になめらかにしてください。

### サイズ

片側の体積（mL）で 100、200、300、400、534.21、635.07、743.54、859.93、**984.55（最大）** です。ほかの値はエラーになります。

### 揺れを強くする

```python
SwayModel(400, "bra", adult=True, softness=1.5, damping=0.5)
```

| パラメータ | 範囲 | 効き方 |
|---|---|---|
| `softness`（柔らかさ） | 1（標準）〜2 | 大きいほど揺れの幅が増える。幅はおよそ同じ倍率になる |
| `damping`（減衰） | 1（標準）〜0.25 | 小さいほど、止まった後の揺れが長く残る |

見た目の調整用です。FEMと比べたのは標準の値だけです。[どのくらい変わるか](docs/USAGE.ja.md#6-揺れを強くする)

## FEMとどれくらい合うか

走り1周期の、先端の上下幅です（mm、FEM → このモデル）。新しい動きでの実力は「初めての走り」で見てください。

| サイズ | 条件 | 初めての走り | 調整に使った走り |
|---|---|---|---|
| 400 mL | なし | 57.4 → 61.1（+6%） | 52.7 → 54.4 |
| 400 mL | ブラ | 37.1 → 33.3（−10%） | 22.4 → 22.5 |
| 400 mL | ビキニ | 49.4 → 42.9（−13%） | 37.7 → 34.5 |
| 400 mL | スポブラ | 30.2 → 18.5（−39%）※ | 18.9 → 13.9 ※ |
| 743.54 mL | なし | 84.8 → 97.2（+15%）※ | 84.8 → 84.2 |
| 743.54 mL | ブラ | 73.7 → 60.3（−18%） | 51.8 → 50.8 |
| 743.54 mL | ビキニ | 73.8 → 74.4（+1%）※ | 65.9 → 66.5 |
| 743.54 mL | スポブラ | 54.8 → 46.5（−15%）※ | 39.7 → 38.1 ※ |

※ FEM側の計算が怪しい組です（要素のつぶれ、または布の交差）。

ゆるやかなダンスでは、9サイズすべてを比べました。調整外の動きで初めて評価した21組の平均誤差は、
19点のRMSEで0.61 mm、先端の上下幅で0.59 mmです。

`python tools/with_naturust.py validation/validate.py` で、`validation/fem/` のFEMの変位から52件の比較をすべて計算し直せます
（[結果](validation/results.csv)）。

### 限界

- **スポブラは、まだ当てになりません。** 走りでは揺れが小さく出すぎます
- 984.55 mLより大きいサイズと、間のサイズは使えません。大きいほうの2サイズは、ダンスでしかFEMと比べていません
- 右側は左側の鏡写しです。右側だけのFEMは計算していません
- 腕を上げる、触れる、寝る、逆さになる動きは扱えません
- 大きな回転ジャンプや、走りより強い衝撃は、同梱の検証に入っていません
- コマ数で結果が変わります。167 fpsの入力と比べ、走りの先端の幅は60 fpsで1〜4%、30 fpsで4〜12%小さく出ました。60 fps以上で使ってください
- FEMは、大人の体型1つ、材料の値1組、粗いメッシュで計算しています。実際の体には個人差があります

## 速さ

Apple M2（8コア）、macOS 27.2、rustc 1.92.0、Python 3.11.2、releaseビルドで、ほかのプログラムも動いている状態で測りました。
[測定条件と測り方](docs/RUST.ja.md#7-速さ)

| | NatuPy | NatuRust |
|---|---|---|
| 1ステップ、400 mL `none`、60 Hz | 663 µs | Rustから2.95 µs（225倍）、Pythonの `step()` で5.33 µs |
| 群衆の1人（2モデル）、1コマあたり | 1.36 ms | 6.19 µs（約220倍） |
| 60 fpsの1コマ（16.7 ms）に計算が収まる人数（描画は含まない） | 約12人 | 1スレッドで約2,560人、8スレッドで約9,000〜11,000人 |
| 1コマ分を10,000頂点に配分（回転あり） | | 108 µs |

速くなっても、FEMと比べた精度は変わりません。含まないもの：サイズ、条件、物理の追加と、モデルの点の追加（どれも新しいFEMのデータが必要です）、
GPU版、WebAssembly、UnityやUnrealなどのエンジン向けのC言語の接続部。

## 論文

式の導出、係数の決め方、検証の詳細は論文にまとめています。

> るー「3Dアバター適用に向けた胸部動的FEM変位応答の非線形簡易式フィッティング」2026年12月29日（3ページ）
> [日本語版](paper/NatuPy_paper_ja.pdf) · [英語版](paper/NatuPy_paper_en.pdf)

| 論文での呼び方 | NatuPyとNatuRustでは |
|---|---|
| 個別式 | `SwayModel` の標準設定（`softness=1`、`damping=1`） |
| 新規走行入力 / 旧走行入力 | `validation/run_unseen.csv` / `run_fitted.csv` |
| 初検証・調整・追加と既評価（ダンス） | `validation/results.csv` の `unseen`・`fitted`・`development` |

論文にある、9サイズの間を補う計算（`coeff_root`）は、NatuPyにもNatuRustにも入っていません。

## 大人の体だけに

大人の体を表すモデルです。使うときに `adult=True` の指定が必要です。大人のキャラクターだけに使ってください。
これは作者からのお願いで、ライセンスに条件を足すものではありません。

## 開発

Python版のNatuPyは、比較の基準として `src/natupy/` に残しています。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install . './crates/naturust-py[numpy]' pytest mypy
python -m pytest tests
python -m pytest crates/naturust-py/tests
cargo test --locked --workspace
python tools/with_naturust.py validation/validate.py --check
```

テストでは、36組すべてを元の研究用コードの出力と比べます（差は1e-6 mm以内）。CIはLinuxとWindowsで試験します。
macOSは当面CIに入っておらず（Issue #34）、Apple M2の実機で手で確かめています。

## 作者とライセンス

NatuPy、モデル、係数、FEMのデータ、論文は、るーさん（X: [@ru__ru__ru__ru](https://x.com/ru__ru__ru__ru)）の成果です。NatuRustはその移植です。

コード、係数、FEMの変位のすべてが [MIT](LICENSE) です。
Copyright (c) 2026 るー（X: [@ru__ru__ru__ru](https://x.com/ru__ru__ru__ru)）

検証用の動きの1つは、別のMITのプロジェクトをもとにしています（[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）。
