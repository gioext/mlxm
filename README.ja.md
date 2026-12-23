# mlxm

[English](README.md)

`mlx-lm` を軽くラップし、Hugging Face キャッシュ内のモデル管理・ローカルサーバー操作・HTTP 経由での質問を短い操作で行える Go 製 CLI です。

`mlxm list` で表示される **1始まりの番号**、または **モデル名（`org/repo`）** のどちらでも対象モデルを指定できます。

## 動作環境

- **OS**: macOS（Apple Silicon、`mlx-lm` の動作環境に準拠）
- **Go**: `1.27` 以上
- **uv**: `mlx-lm` のインストール・アップデート（`mlxm install` / `mlxm upgrade`）に利用
- **mlx-lm**: 未導入の場合は `mlxm install` で `uv tool` 経由で導入可能

## ビルド・インストール

```bash
# PATH の通った場所へインストール
go install .

# またはカレントディレクトリへビルド
go build -o mlxm .
```

## コマンド一覧

### モデル管理

| コマンド | 説明 |
| :--- | :--- |
| `mlxm list` (`ls`) | Hugging Face キャッシュ内のモデルを番号・サイズ・更新日時付きで一覧表示 |
| `mlxm info <番号\|モデル名>` | モデルのキャッシュパス、スナップショット、量子化情報などの詳細を表示 |
| `mlxm pull <モデル名> [オプション...]` | Hugging Face からモデルを事前ダウンロード（`hf download` へオプション透過） |
| `mlxm delete <番号\|モデル名> [-y\|--yes]` (`rm`) | キャッシュから対象モデル（および未参照の共有実体ファイル）を削除。`-y` / `--yes` で確認省略 |

### サーバー管理・質問

`serve` と `ask` のデフォルト `--max-tokens` は **`4096`** です（明示指定した場合は指定値を優先します）。

| コマンド | 説明 |
| :--- | :--- |
| `mlxm serve <番号\|モデル名> [-d\|--daemon] [オプション...]` | ローカルサーバーを起動（`mlx_lm server` ラッパー。`-d` でバックグラウンド起動） |
| `mlxm status` | 稼働中サーバーの有無・モデル名・PID・URL・ログパスを表示 |
| `mlxm stop` | 稼働中のサーバーを停止 |
| `mlxm ask [質問文] [オプション...]` | 稼働中サーバーの `/v1/chat/completions` へストリーミング送信して回答を表示（標準入力からのパイプ入力にも対応） |

**`mlxm ask` の思考パート表示と主なオプション**
- 思考パートの受信中は端末上に `Thinking...` を表示し、回答パートが始まると `Thinking...` を消して回答本文のみをリアルタイム表示します（出力先がパイプ等の場合は `Thinking...` を出さず回答本文のみ出力）。
- `--show-thinking`：思考パートもそのまま表示する
- `--max-tokens`, `-m <数>`：最大トークン数（デフォルト `4096`）
- `--temp <数値>`：Temperature
- `--system <文面>`：システムプロンプト
- `--url <URL>`：接続先サーバー URL を明示指定（未指定時は稼働中の `mlxm serve` へ自動接続）
- `--model <モデル名>`：リクエストするモデル名を明示指定

### 環境管理

| コマンド | 説明 |
| :--- | :--- |
| `mlxm install` | `uv tool install mlx-lm` を実行して `mlx-lm` をインストール |
| `mlxm upgrade` | `uv tool upgrade mlx-lm` を実行して `mlx-lm` をアップデート |
| `mlxm version` (`-v`, `--version`) | `mlxm` と `mlx-lm` のバージョンを表示 |
| `mlxm help` (`-h`, `--help`) | ヘルプを表示 |

## 使用例

```bash
# mlx-lm をインストール
mlxm install

# キャッシュ済みモデルを一覧表示
mlxm list

# 1番のモデルの詳細（サイズ・量子化ビット数など）を確認
mlxm info 1

# 1番のモデルをバックグラウンドでサーバー起動
mlxm serve 1 -d

# 稼働中サーバーへ質問（思考中は Thinking... と表示され、回答パートのみ出力）
mlxm ask "Goの特徴を3行で教えて"

# 標準入力から質問を渡す
echo "要約してください" | mlxm ask

# 思考パートもあわせて見る
mlxm ask "論理パズルを解いて" --show-thinking

# サーバーの状態確認と停止
mlxm status
mlxm stop

# 1番のモデルをキャッシュから削除
mlxm delete 1
```

## 参照するディレクトリ・環境変数

- **モデルキャッシュ**: `HF_HUB_CACHE` → `HF_HOME/hub` → `~/.cache/huggingface/hub` の優先順で探索します。
- **サーバー状態・ログ**: `MLXM_STATE_DIR` → `~/.cache/mlxm` に `server.json` と `server.log` を保存します。
