# Pitch Server

人聲旋律比對 API 和 HTML 介面。接受 MP3 上傳，先使用 Demucs 分離人聲，再以 pYIN 估計人聲音高。比對時會用 Faster-Whisper 嘗試辨識歌詞並對齊音高時間。歌唱轉錄可能有誤，頁面會把辨識結果標成候選內容供聆聽核對。

## 執行

需要 Python 3.9 或更新版本。

```powershell
cd pitch-server
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py -m uvicorn app.main:app --reload
```

服務啟動後可在 `http://127.0.0.1:8000/docs` 使用互動式 API 文件。
也可直接開啟 `http://127.0.0.1:8000/` 使用雙音檔 HTML 比對頁。

## API

- `GET /health`：確認服務運作狀態。
- `POST /analyze`：multipart/form-data 欄位 `file`，上傳 MP3，最大 25 MB。預設回傳合併後的 `note_events`；若要附加每 0.1 秒取樣的 `frames`，加上 query parameter `include_frames=true`。
- `POST /compare`：multipart/form-data 欄位 `file_a` 和 `file_b`，各上傳一首 MP3。只比對分離後的人聲旋律，忽略整段移調，並允許相鄰音程有最多 1 個半音差異；回傳相似區段起訖秒數、對應歌詞、逐詞估計音高和整首摘要。最低需要連續 7 個音符相似，最多回傳 20 個區段。

`/compare` 會另外載入 Faster-Whisper `small` 多語模型辨識人聲歌詞，首次下載模型並以 CPU 執行可能需要一些時間。console 會列出人聲分離、音高估計、歌詞轉錄和旋律比對等階段。

第一次分析時 Demucs 會下載人聲分離模型，並以 CPU 執行，時間會較久。`note_events` 每筆代表一段連續的音符，包含開始與結束時間、音符、音高 Hz 中位數和平均可信度。輸出會平滑短暫音高跳動、填補同音符間不超過 0.12 秒的短斷音，並略過短於 0.06 秒的片段。`include_frames=true` 時，`frames` 約每 0.1 秒一筆；未偵測到穩定音高時，該筆的 `pitch_hz` 和 `note` 會是 `null`。
