# 參與貢獻

[English](CONTRIBUTING.md) | 繁體中文 · [回到 README](README.zh-TW.md)

謝謝你願意幫忙。這是 [Agent Atlas 技術與實戰交流](https://agentic-system-lab.github.io/agent-atlas-learning/)的教學專案，這個網頁最重要的一點是：它畫出來的，就是迴圈裡真正發生的事，兩種語言都一樣。貢獻要注意的事，大多是從這裡來的。這一頁說明怎麼回報問題、準備環境、修改、檢查和送出；完整的規則在 [AGENTS.md](AGENTS.md)。

## 提問、回報問題與提出需求

先找找有沒有人提過，再到 https://github.com/Agentic-System-Lab/agent-loop-visualizer/issues 開 issue，中文或英文都可以。

- **小模型答錯，通常不是 bug。** Gemma 4 E2B 重複同一個搜尋、Qwen 把自己的程式寫壞、模型說它聽不到錄音，正是這個網頁要讓你看到的（「[已知限制](docs/limitations.zh-TW.md)」）。bug 是網頁顯示的跟實際發生的不一樣、出現錯誤或當掉、某一步一直跑不完，或某個設定沒有作用。
- 說明你跑的是什麼：作業系統和裝置（側欄上方會顯示）、用什麼跑模型（transformers、vLLM (Docker)，或 `VLLM_URL` 的伺服器和它的參數）、用什麼跑迴圈（內建 harness 或 pi，以及 pi 用的模型）、模型、側欄的設定、網頁的語言和你問的問題。附上 step 卡片和錯誤訊息的截圖最有幫助。
- 不該公開的不要貼上來：API key 和 token、伺服器的位址、你附上的私人檔案。
- 想讓網頁支援某個模型：在 vLLM 伺服器上選了網頁不認得的家族的模型，網頁會附上一個已經填好的 issue；其他模型請開 issue，寫上它在 Hugging Face 上的 id 和它 `config.json` 裡的 `model_type`。
- 安全性問題，例如別台機器能透過這個網頁、pi 問的模型端點或沙箱碰到你的電腦：請不要寫在公開的 issue 裡。repository 的 Security 分頁有 Report a vulnerability 的話，從那裡私下回報；沒有的話，開一個 issue 說你有安全性問題要回報、不寫細節，維護者會跟你聯絡。

## 準備環境

完整的需求在「[安裝與設定](docs/setup.zh-TW.md)」。大部分的修改只需要這兩行：

```bash
just sync       # Python 3.12 和鎖定版本的套件
just check      # checks.yml 在 pull request 上跑的：lint、型別、測試，以及只裝 pygments 產生運作說明
```

`just check` 跑的測試不載入模型權重、不連網路，所以不需要模型，也不需要 Docker。只有用到它們的測試才需要 `just download`、`just sandbox`、Docker、vLLM 伺服器和 pi（見[下面](#檢查你的修改)）。沒有 just 的話，每個指令背後的那一行在「[用 just 跑這些指令](docs/setup.zh-TW.md#用-just-跑這些指令)」。

## 動手修改之前

先讀 docs/ 裡跟你要改的部分有關的頁面：檔案的分工和一輪的事件在「[架構](docs/architecture.zh-TW.md)」，其他還有「[解碼迴圈與 MTP](docs/decoding.zh-TW.md)」、「[附件與程式沙箱](docs/files.zh-TW.md)」、「[在 vLLM 上跑模型](docs/vllm.zh-TW.md)」、「[pi 當 harness](docs/pi.zh-TW.md)」和「[測試](docs/testing.zh-TW.md)」。[AGENTS.md](AGENTS.md) 是用英文寫給 coding agent 看的，但裡面的每一條規則，人也一樣要遵守。修改時最常碰到的是這幾條：

- **agent 不認識網頁。** `agent/` 裡沒有任何東西 import `app/`、Streamlit 或任何負責畫面的東西；它只用事件回報發生了什麼，`app/render.py` 再從事件畫出網頁。新增或修改一個事件，也要改 `render.py`、`docs/guide/guide.py` 裡的 `EVENTS` 表，以及 `docs/architecture.md` 和它中文版裡的事件列表。
- **模型專屬的東西只放在 `agent/model_families/`。** harness、backend 和網頁裡都沒有「if Gemma」；模型之間不同的地方，都放在它的 `Family` 上（「[支援更多模型](docs/architecture.zh-TW.md#支援更多模型)」）。
- **網頁只顯示真正發生的事。** `simple_backend.py` 的 greedy 解碼和 `model.generate()` 完全相同，MTP 也從不改變寫出來的內容；檢查這些的測試不要放寬。backend 或 harness 回報得比較少時，網頁就省略沒回報的部分，不會自己補上。
- **模型寫出來的東西一律先跳脫（escape）**，才能放進網頁。
- **人看得到的每個字都要有兩種語言，並排寫在一起**：程式裡是 `pick(lang, "中文", "English")`，資料裡是 `{"zh": ..., "en": ...}`。不要加只有一種語言的字串。中文用台灣慣用的繁體中文和網頁已經在用的詞（context 是脈絡、environment 是環境，還有停止、工具、特殊 token、推測解碼；token、prefill、KV cache 保留英文）；英文也用網頁的詞和標籤（context、harness、environment，step 是迴圈的一圈、turn 是一個問題，Use tools、Max steps）。
- **網頁只在 localhost 上**，而且要等側欄要求了，才會執行 `docker` 或 pi。

## 檢查你的修改

開 pull request 之前先跑 `just check`：CI 在 pull request 上跑的就是它。ruff 和 mypy 報出來的問題要修好，不要讓它們閉嘴；真的要忽略，旁邊要寫上理由。這個專案沒有設定 formatter，所以請照著周圍的程式碼手動排版，沒改到的行就維持原樣。

- **測試**：新的行為用假的元件來測：`tests/fakes.py` 的 `FakeLLM` 代替模型、`tests/fake_pi.py` 代替 pi，整個網頁用 Streamlit 的 `AppTest`（「[測試](docs/testing.zh-TW.md)」列出每個檔案測什麼）。測試的名字是一句描述行為的英文句子，例如 `test_observation_is_in_the_next_prompt`。
- **真的模型**：改了解析、prompt、停止 token 或解碼迴圈之後，有模型的話就跑 `just test-models`（`just test` 裡的 `tests/test_chat_template.py` 要等模型下載到 `models/` 才會跑），並在 pull request 裡寫明它們跑了還是跳過了。vLLM 和 pi 也一樣，對應的是 `just test-vllm`、`just test-vllm-docker` 和 `just test-pi`。
- **新的附件格式**需要 `tests/samples.py` 裡的範例檔、一個解碼的測試，以及一個拿它問兩個模型的真模型測試。
- **運作說明是用文字找到它引用的程式碼。** 修改碰到它引用的行時，`tests/test_guide.py` 會失敗，並列出是哪幾節。把每一節的中英文都重讀一遍，改掉已經不對的地方，再跑 `just guide-snapshot`，把 `tests/guide_excerpts.txt` 和修改一起 commit；沒有重讀過，就不要重新產生它。

## 文件

README 保持簡短，細節放在 docs/，一個主題一頁，每頁的英文 `<name>.md` 旁邊是中文的 `<name>.zh-TW.md`，兩者說的內容相同。讓其中任何一處變得不正確的修改，要在同一個 commit 裡更新兩種語言。新的頁面要在最上方連到另一種語言的版本、連回它的 README，並加進兩份 README 的表格。網頁的修改讓 `docs/screenshot-en.png` 或 `docs/screenshot-zh.png` 過時的話，請在 pull request 裡說明。

修正翻譯、錯字，或讓你看不懂的說明，跟程式碼一樣受歡迎。如果你只會寫其中一種語言，請在 pull request 裡說明，請人幫忙寫另一種：只有一種語言的修改不會被合併。

## Commit 與 pull request

- 從 `main` 開分支，pull request 也送到 `main`，一個 pull request 只做一件事。
- 程式碼、註解、docstring、測試名稱和 commit 訊息都用英文。每個模組開頭都有 docstring，說明它的用途和它跟其他部分的關係；註解用完整的句子說明為什麼。
- commit 訊息的第一行是祈使句，說使用者會看到什麼改變（`Keep How it works' tabs on one line that scrolls`），接下來的內文說明改了什麼、為什麼。
- pull request 裡說明對使用網頁的人來說改了什麼、為什麼，跑了哪些檢查，跳過了哪些（模型、沙箱、vLLM、pi）。

## 用 coding agent 協助

這個專案是由 Claude Code 協助撰寫的。你用的 coding agent 會讀 [AGENTS.md](AGENTS.md)（`CLAUDE.md` 指向它），它拿到的規則和這一頁相同。作者仍然是你：讀過它寫的東西、實際跑過，畫面上看得到的修改也要用瀏覽器看過。

## 授權

你貢獻的內容和其他程式碼一樣，以 [Apache License 2.0](LICENSE) 授權（授權條款第 5 條）。加入不是你自己做的檔案（例如附件用的範例檔）時，它的授權必須允許這樣使用，並在兩份 README 的「授權」一節寫上它的來源。
