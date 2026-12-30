# NTU Visual Place Recognition & Adaptive Search System

## 1. System Overview (Dual-Mode Architecture)
This system is designed to work in **two directions** while staying fast, lightweight, and adaptable:

1. **Photo-to-Place (Visual Recognition):** User snaps a photo of a building, corridor, or specific corner at NTU $\rightarrow$ System returns the exact location, sub-zone/corner, and confidence score in milliseconds.
2. **Description-to-Place (Adaptive Text Search):** User types a vague description (e.g., *"the wooden building with the quiet study corner near the staircase"* or *"that dimsum-basket building with round tutorial rooms"*) $\rightarrow$ System identifies the location and displays a clean, distraction-free reference image of that exact spot.

---

## 2. Phase 1: Automated Ingestion & "Cluster-First" Auto-Labeling
You do **not** need to label video frames one by one. Instead, use an automated **Human-in-the-Loop (HITL)** pipeline where AI does 95% of the work and you only verify grouped results.

### Step-by-Step Pipeline
1. **Source Collection:** Gather 5–15 recent (2023–2026) 4K NTU walking tours/vlogs and official 360° virtual tours. Source list: `ntu_youtube_video_sources.md` (24 videos: 21 YouTube + 3 Bilibili, downloaded locally as files 01–24).
2. **Metadata & Transcript Extraction:** Pull the video's **chapter timestamps** and **auto-generated transcript**. Vloggers frequently narrate where they are (*"Now we're walking into Gaia Level 2"*), which gives you coarse location boundaries automatically.
3. **Smart Frame Filtering (Automated):**
   * Sample frames at `0.5–1 fps` via FFmpeg.
   * **Blur Filter:** Drop motion-blurred frames using Laplacian variance.
   * **Distraction Filter:** Run a fast face/person detector (e.g., MediaPipe or YOLO-Nano) and OCR text-density check to flag frames that have big vlogger faces, heavy subtitles, or corner watermarks.
4. **Visual Clustering into "Corners":**
   * Extract embeddings for every remaining frame using a pretrained vision model (**DINOv2-S** or **SigLIP**).
   * Cluster frames by **visual similarity + video timestamp proximity** (e.g., using HDBSCAN).
   * *Result:* 600 raw frames collapse into ~20–30 distinct **Scene Clusters** (e.g., *Cluster 14 = Gaia Level 2 Timber Staircase Corner*).
5. **AI Auto-Labeling & Description Generation:**
   * Send 2–3 representative frames from each cluster + the matching transcript snippet + any OCR room codes (`N2.1`, `LHS-TR`, `LT20`) to a fast Vision-Language Model (VLM).
   * The VLM outputs a structured JSON for each cluster:
     * `building`: e.g., `"Gaia (Nanyang Business School)"`
     * `sub_zone_or_corner`: e.g., `"Level 2 Atrium Timber Bench Corner"`
     * `visual_description`: e.g., `"Warm wooden slats, curved balcony railing, glass skylight, quiet study tables with power sockets."`
     * `confidence`: `High / Medium / Low`
6. **Your Double-Check (HITL):** You review a simple table of the 20–30 clusters (not 600 frames), fix any wrong building names, and approve.

---

## 3. Phase 2: Fast & Accurate Recognition Engine (Photo-to-Place)
To keep inference fast without training a massive custom neural network from scratch, use a **retrieval-based pipeline** with a conditional fallback:

| Stage | Component | Speed | Role |
| :--- | :--- | :--- | :--- |
| **1. Coarse Filter** | Optional GPS / Wi-Fi BSSID / Building filter | `< 1 ms` | Shrinks search space to nearby buildings if available |
| **2. Global Embedding** | **DINOv2-S + SALAD**, **MixVPR**, or **SigLIP** (ONNX Runtime) | `~2–15 ms` | Encodes room geometry, textures, and corner fixtures into a compact vector |
| **3. Vector Search** | **FAISS** or **NumPy** cosine similarity | `< 1 ms` | Matches query photo against indexed cluster embeddings |
| **4. Confidence Check** | Top-1 vs. Top-2 margin check | `< 1 ms` | Determines if the match is specific enough to name a **corner**, or only confident enough to name the **building** |
| **5. Conditional OCR** | **RapidOCR / PaddleOCR** | *Only if ambiguous* | Reads room codes or signage to break ties in look-alike corridors |

### Handling "Corner-Level" Confidence
* **High Confidence (Big gap between Top-1 & Top-2):** Return the exact corner/sub-zone (e.g., *"The Hive — Level 3 Spiral Staircase Study Nook"*).
* **Medium Confidence (Same building, close corners):** Return the building/floor only (e.g., *"North Spine — Level 2 Corridor"*) and ask the user to pan slightly toward a doorway or sign.

---

## 4. Phase 3: Adaptive Search (Vague Description-to-Place)
Because Phase 1 generates rich VLM descriptions and multimodal embeddings for every corner, supporting vague user queries becomes seamless:

1. **Hybrid Retrieval:**
   * **Multimodal Visual-Text Match (SigLIP / OpenCLIP):** Matches the user's text query directly against the *image embeddings* of NTU corners (great for visual traits like *"green roof"*, *"round concrete pods"*).
   * **Semantic Text Match (Text Embeddings / BM25):** Matches the user's query against the VLM-generated `visual_description`, nicknames (*"Dim Sum Building"* $\rightarrow$ *The Hive*), and facilities (*"power sockets"*, *"aircon study area"*).
2. **Re-Ranking:** Combine both scores to return the top 1–3 matching NTU locations/corners, even if the user has no idea what the building is officially called.

---

## 5. Phase 4: Reference Image Database vs. Google Search Fallback

### Curated Local "Hero Image" Database (Recommended Primary)
For every approved cluster/corner, automatically pick **1–3 "Hero Images"** to display to users:
* **Selection Criteria:** Highest sharpness score, zero/minimal detected faces, zero/minimal OCR text overlays (no YouTube subtitles/watermarks), and centered architectural framing.
* **Source Attribution:** Render a clean, semi-transparent pill in the bottom-right corner (e.g., `Source: [Channel Name] via YouTube`).
* **Why this beats live Google Search:**
  * **Speed:** Instant load (`< 20 ms` from local storage/CDN) vs. `500 ms+` for external search APIs.
  * **Granularity:** Google Images has thousands of photos of *The Hive exterior*, but almost none of *North Spine Level 3 quiet bench corner*. Your clustered database actually has the exact corner.

### Smart Fallback Strategy (When No Clean Image Exists)
Defaulting blindly to a raw Google Image Search feels redundant—users could just Google it themselves. Instead, use a **3-tier fallback**:
1. **Tier 1 (Best):** Serve your curated, clean Hero Image with bottom-right attribution.
2. **Tier 2 (Partial Data):** If you know the location from text/metadata but lack a clean photo, show a **structured Location Card** (exact block/level, nearest landmark, walking directions, and campus map pin).
3. **Tier 3 (Optional External Link):** Include a subtle button (*"View more photos on Google Maps / Web"*) rather than scraping/injecting noisy Google search thumbnails directly into your UI.

---

## 6. Key Trade-Offs & ToS Reality Check
* **Prototype vs. Public Release:** Using YouTube frames with bottom-right attribution is great for a private, personal, or academic prototype—it is ethical and transparent, **but attribution does not override YouTube's Terms of Service or copyright** if you launch publicly or commercially.
* **Upgrade Path:** Build and validate the entire pipeline using YouTube + 360° tours first. If you decide to release the app publicly to NTU students, you can progressively replace the Hero Images with Creative Commons photos (Wikimedia/Mapillary) or quick self-captured phone clips without changing a single line of your core architecture.