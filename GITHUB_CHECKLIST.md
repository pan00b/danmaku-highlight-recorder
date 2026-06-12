# GitHub 公開前チェックリスト

- [ ] `python validate_project.py` を実行し、すべて `[OK]` になることを確認する
- [ ] `run_demo_check.bat` が最後まで正常終了することを確認する
- [ ] Demo Mode の Monitor、Charts、Highlights のスクリーンショットを撮る
- [ ] README の Screenshots に最新画像を追加する
- [ ] API key、token、`.env`、`.env.local` が含まれていないことを確認する
- [ ] `results/` の生成物をコミットしない
- [ ] `data/sessions/` の生成物をコミットしない
- [ ] `results/.gitkeep` と `data/sessions/.gitkeep` は残す
- [ ] `PROJECT_SUMMARY_JA.md` の表現と面接用説明を確認する
- [ ] README の Installation と How To Run を実機で確認する
- [ ] GitHub repository description を設定する

推奨 description:

> Multi-room live comment spike detector built with Python and Streamlit, featuring causal rolling thresholds, Demo Mode, and YouTube Live Chat API integration.

公開前の最終確認例:

```powershell
python generate_sample_data.py
python main.py
python validate_project.py
```

本プロジェクトは YouTube 動画をダウンロードまたは録画しません。実プラットフォームとの連携には、公式 API または許可されたインターフェースのみを使用します。
