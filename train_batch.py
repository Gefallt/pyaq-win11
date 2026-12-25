from p2learn import learn_p2

# 試したい学習条件のリスト（辞書形式で並べる）
experiments = [
    {
        "model_no": 21,
        "sgf_dir": "sgf-zero/",
        "epochs": 15,
        "lr_": 1e-3,
        "batch_size": 64,
    },
    {
        "model_no": 22,
        "sgf_dir": "sgf-white/",
        "epochs": 20,
        "lr_": 1e-3,
        "batch_size": 64,
    },
    {
        "model_no": 23,
        "sgf_dir": "sgf-non/",
        "epochs": 30,
        "lr_": 5e-4,
        "batch_size": 128,
    },
]

if __name__ == "__main__":
    for i, config in enumerate(experiments, 1):
        print("=" * 50)
        print(
            f"【実験 {i}/{len(experiments)}】 model_no={config['model_no']} を開始します"
        )
        print(f"条件: {config}")
        print("=" * 50)

        # **config と書くことで、辞書の中身をそのまま関数の引数として渡せる
        learn_p2(**config)

    print("\nすべての学習が完了しました！")
