# Data format

A minimal working example is provided in [`../assets/test.json`](../assets/test.json).

## 1. JSON manifest schema

Each entry in a manifest file is a single video clip:

```jsonc
{
  "source_id": "openvid_00001234",       // unique id, used for filenames
  "cos_url":   "videos/00001234.mp4",    // local path or HTTP/HTTPS URL
  "duration":  5.12,                     // seconds, optional but recommended
  "fps":       24,                       // optional
  "video_size": [1280, 720],             // [width, height], optional

  // ---- structured caption (MTSS format) ----
  "structured_caption": {
    "english": {
      "scene_description": "...",
      "global_style": "...",
      "references": [
        {
          "ref_id": "PERSON_1",
          "type": "person",
          "semantic_description": "...",
          "appearance_anchor": {
            "id_features": { "detail_description": "...", "timestamp": "2.1" },
            "attributes": { "clothing": "...", "hairstyle": "..." }
          }
        },
        {
          "ref_id": "SCENE_1",
          "type": "scene",
          "semantic_description": "..."
        }
      ],
      "events": [ ... ],
      "shots": [ ... ]
    }
  },

}
```