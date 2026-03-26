# Audio Extension Models — Alternatives to VampNet

Research into open-source models that can **extend, continue, or outpaint** existing audio, suitable for integration into AtypicWay's Extension tab.

---

## Current State

Your `generate_vampnet()` in [generation.py](file:///Users/sevki/Documents/repos/agents/atypicway/src/atypicway/generation.py#L160-L265) is currently a **simulation** — it uses FM synthesis + crossfading to fake the extension behavior. None of the candidates below are integrated yet, so all are on equal footing.

---

## Candidates

### 1. MusicGen Continuation (Meta AudioCraft)
| | |
|---|---|
| **Source** | `facebook/musicgen-small`, `medium`, `large`, `melody` |
| **License** | MIT (code) / CC-BY-NC 4.0 (weights) |
| **What it does** | Text-to-music + **audio continuation**. You feed it an existing audio clip + a text prompt and it generates a natural continuation. |
| **Why it fits** | You already have MusicGen loaded for Generation (Step 2). Reusing the same model for extension means **zero additional VRAM cost**. The `model.generate()` API supports an `audio_inputs` kwarg for continuation. |
| **Strengths** | Easiest to integrate (already in your stack), strong musical coherence, text-guided, multiple model sizes |
| **Weaknesses** | Max ~30s per generation (you'd need to loop for longer extensions), non-autoregressive variants are faster but lower quality |
| **Integration effort** | ⭐ Low — add `audio_inputs` to your existing `generate_audiocraft()` call |

> [!TIP]
> This is the **lowest-hanging fruit**. You can add a `continuation` mode to your existing MusicGen integration with minimal code.

---

### 2. MAGNeT (Meta AudioCraft)
| | |
|---|---|
| **Source** | `facebook/magnet-small-10secs`, `medium-10secs`, `medium-30secs` |
| **License** | MIT (code) / CC-BY-NC 4.0 (weights) |
| **What it does** | Masked Audio Generation using a **Non-Autoregressive Transformer**. Similar to VampNet's masking approach but from Meta's AudioCraft family. Generates music from text, **7× faster** than MusicGen. |
| **Why it fits** | It's part of AudioCraft — same library, same architecture family. Supports masked generation which is conceptually closest to what VampNet does. |
| **Strengths** | Very fast inference (non-autoregressive), same ecosystem as MusicGen, good quality |
| **Weaknesses** | Limited to 10s or 30s clips, no explicit "continuation from audio" API (would need masking trick), less community adoption |
| **Integration effort** | ⭐⭐ Medium — same library but different model class |

---

### 3. Stable Audio Open (Stability AI)
| | |
|---|---|
| **Source** | `stabilityai/stable-audio-open-1.0` |
| **License** | Stability AI Community License |
| **What it does** | Latent diffusion model for audio. Generates up to 47s of audio from text. **Stable Audio 2.5** (commercial) adds inpainting, but the open model can still do basic continuation via prompt + initial noise conditioning. |
| **Why it fits** | You already have a placeholder for Stable Audio in your generation pipeline. The open model supports fine-tuning on custom data. |
| **Strengths** | High quality output, diffusion-based (different flavor from transformer models), fine-tunable |
| **Weaknesses** | Open version lacks explicit inpainting/continuation API, needs creative workaround for extension, heavier VRAM |
| **Integration effort** | ⭐⭐ Medium — already partially integrated, needs continuation logic |

---

### 4. AudioLDM 2
| | |
|---|---|
| **Source** | `cvssp/audioldm2`, `audioldm2-music` |
| **License** | Apache 2.0 |
| **What it does** | Latent diffusion model for text-to-audio. Supports **inpainting** and **super-resolution**. Can generate arbitrary-length audio via Hugging Face Diffusers. |
| **Why it fits** | Excellent for audio inpainting — you could mask the "future" portion to generate a continuation that blends with the existing audio. Apache 2.0 license is very permissive. |
| **Strengths** | Inpainting support, arbitrary length generation, permissive license, well-supported in Diffusers |
| **Weaknesses** | Primarily optimized for sound effects/speech (music variant exists but is less battle-tested), slower than transformer models |
| **Integration effort** | ⭐⭐ Medium — standard Diffusers pipeline, inpainting requires masking setup |

---

### 5. MusicGen-Stem (Multi-Stem)
| | |
|---|---|
| **Source** | Research project, code available |
| **License** | Research |
| **What it does** | Extension of MusicGen that generates music with **separate stems** (drums, bass, etc.). Can edit/fill missing stems and build compositions iteratively. |
| **Why it fits** | Perfect match for AtypicWay's stem-based workflow. You could extend individual stems while maintaining coherence across all stems. |
| **Strengths** | Stem-aware generation, coherent multi-track output, builds on proven MusicGen architecture |
| **Weaknesses** | Research-stage, less polished, limited community support, may not have official weights |
| **Integration effort** | ⭐⭐⭐ High — custom model, research code |

---

## Comparison Matrix

| Model | Audio Continuation | Text-Guided | Runs Locally | VRAM (min) | Speed | Already in Stack | License |
|---|---|---|---|---|---|---|---|
| **MusicGen Continuation** | ✅ Native | ✅ | ✅ | ~4GB | Medium | ✅ Yes | CC-BY-NC |
| **MAGNeT** | ⚠️ Via masking | ✅ | ✅ | ~4GB | **Fast** (7×) | Partial | CC-BY-NC |
| **Stable Audio Open** | ⚠️ Workaround | ✅ | ✅ | ~8GB | Slow | Partial | Community |
| **AudioLDM 2** | ✅ Inpainting | ✅ | ✅ | ~8GB | Slow | ❌ | Apache 2.0 |
| **MusicGen-Stem** | ✅ Stem-aware | ✅ | ✅ | ~6GB | Medium | ❌ | Research |

---

## Recommendation

> [!IMPORTANT]
> **Start with MusicGen Continuation** — it's already loaded in your app, requires minimal new code, and gives you real AI-powered audio extension immediately.

### Suggested Implementation Order

1. **MusicGen Continuation** — Add `continuation` mode to existing `generate_audiocraft()`. Feed the reference audio as `audio_inputs` and the extension prompt as text. This replaces the VampNet simulation with real AI output immediately.

2. **MAGNeT** — Add as a second Extension model option. Same AudioCraft library, different model class. Significantly faster inference for quick iterations.

3. **AudioLDM 2** — Add for users who want a diffusion-based approach. Good for inpainting use cases (replacing sections rather than just extending).

4. **MusicGen-Stem** — Investigate for a future "stem-aware extension" feature, where extending one stem considers the others for coherence.

### Quick MusicGen Continuation Example

```python
# Minimal code to add continuation to your existing setup
def generate_musicgen_continuation(audio_path, prompt, duration=10, **kwargs):
    model, processor = get_musicgen_model()
    device = get_device()
    
    # Load reference audio
    audio, sr = librosa.load(audio_path, sr=model.config.audio_encoder.sampling_rate)
    audio_tensor = torch.tensor(audio).unsqueeze(0).to(device)
    
    inputs = processor(
        text=[prompt],
        padding=True,
        return_tensors="pt",
    ).to(device)
    
    max_tokens = int(duration * 50)
    
    with torch.no_grad():
        audio_values = model.generate(
            **inputs,
            audio=audio_tensor,        # <-- This enables continuation
            max_new_tokens=max_tokens,
            do_sample=True,
            **kwargs
        )
    
    return audio_values[0].cpu().numpy(), model.config.audio_encoder.sampling_rate
```
