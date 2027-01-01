# PyPI リリース手順

## 初回の設定

PyPI と TestPyPI の各アカウントの Publishing 画面で **GitHub Actions** の pending Trusted Publisher を登録します。

| 項目 | PyPI | TestPyPI |
| --- | --- | --- |
| PyPI Project Name | `naturust` | `naturust` |
| Owner | `takurot` | `takurot` |
| Repository name | `NatuRust` | `NatuRust` |
| Workflow name | `publish.yml` | `publish.yml` |
| Environment name | `pypi` | `testpypi` |

登録先は [PyPI の Publishing](https://pypi.org/manage/account/publishing/) と [TestPyPI の Publishing](https://test.pypi.org/manage/account/publishing/) です。各サービスで初回アップロードが成功するとプロジェクトが作成されます。[PyPI 公式手順](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)

## リリース

手動実行には `publish.yml` がデフォルトブランチにあることが必要です。

1. ルートの `Cargo.toml` の `[workspace.package].version` と `crates/naturust-py/pyproject.toml` の `[project].version` をそろえます。公開するコミットに `v<version>`（例 `v0.1.0`）のタグを付けて push します。
2. 同じタグで `gh workflow run publish.yml --ref v0.1.0` を実行します。TestPyPI にアップロードされ、公開された wheel を使うインストール検証が走ります。
3. TestPyPI での検証が成功したら、同じタグの GitHub Release を公開します。プレリリースを含む Release の公開時に、`pypi` Environment のジョブが本番 PyPI にアップロードし、インストールを検証します。

Linux x86-64（manylinux 2.28）と Windows x86-64 向けに CPython 3.9 以降の wheel を配布します。macOS arm64 を含め、対応する wheel がない環境では sdist からビルドし、Rust 1.85 以上が必要です。macOS wheel の CI は [#34](https://github.com/takurot/NatuRust/issues/34) で追跡しています。
