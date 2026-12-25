import os
import re
import shutil

# 1. 元データがあるフォルダ名
source_dir = "sgf-2"

# 2. コピー先フォルダの定義
dest_dirs = {
    "br": "sgf-br",  # 黒の中押し勝ち (B+R / B+Resign)
    "wr": "sgf-wr",  # 白の中押し勝ち (W+R / W+Resign)
    "bp": "sgf-bp",  # 黒の目数勝ち   (B+数字)
    "wp": "sgf-wp",  # 白の目数勝ち   (W+数字)
    "etc": "sgf-etc",  # その他（持碁、時間切れ、記載なし等）
}

# コピー先のフォルダが存在しなければ自動で作成する
for folder in dest_dirs.values():
    os.makedirs(folder, exist_ok=True)

# 処理した件数を数えるためのカウンター
counts = {"br": 0, "wr": 0, "bp": 0, "wp": 0, "etc": 0}

# 3. sgf-2 フォルダ内のファイルを1つずつチェック
for filename in os.listdir(source_dir):
    # .sgf で終わるファイルだけを対象にする
    if not filename.endswith(".sgf"):
        continue

    filepath = os.path.join(source_dir, filename)

    # ファイルの中身を読み込む（文字コードエラーを防ぐため errors="ignore" を指定）
    with open(filepath, encoding="utf-8", errors="ignore") as f:
        content = f.read()

    # "RE[...]" の中身を取り出す（例: RE[B+R] -> "B+R"）
    match = re.search(r"RE\[(.*?)\]", content)

    if match:
        result = match.group(1).strip()  # 前後の空白を削除

        # 結果の文字によって振り分け先を決める
        if result in ("B+R", "B+Resign"):
            category = "br"
        elif result in ("W+R", "W+Resign"):
            category = "wr"
        elif re.match(r"^B\+\d+(\.\d+)?$", result):  # B+の後ろが数字（整数または小数）
            category = "bp"
        elif re.match(r"^W\+\d+(\.\d+)?$", result):  # W+の後ろが数字（整数または小数）
            category = "wp"
        else:
            category = "etc"
    else:
        # RE[...] の項目自体が見つからなかった場合
        category = "etc"

    # 決まったフォルダにファイルをコピーする（更新日時などもそのまま保持）
    dest_path = os.path.join(dest_dirs[category], filename)
    shutil.copy2(filepath, dest_path)
    counts[category] += 1

# 4. 完了メッセージと結果の表示
print("コピーが完了しました！")
print(f"黒中押し (sgf-br) : {counts['br']} 件")
print(f"白中押し (sgf-wr) : {counts['wr']} 件")
print(f"黒目数勝 (sgf-bp) : {counts['bp']} 件")
print(f"白目数勝 (sgf-wp) : {counts['wp']} 件")
print(f"その他   (sgf-etc): {counts['etc']} 件")
