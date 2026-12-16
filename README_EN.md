# Xbotics Embodied AI Handbook (21 Lectures)

**One-line pitch:** help robots understand instructions and finish physical tasks — a practice-first course from system basics to VLA, RL, VLN, and embodied agents.

> **Primary teaching language: Chinese (zh-CN).** This English page covers orientation, how to run the site, course entry points, and contribution basics.

- Repository: [Xbotics-Embodied-AI-Handbook](https://github.com/Xbotics-Embodied-AI-club/Xbotics-Embodied-AI-Handbook)
- Community guide: [Xbotics-Embodied-Guide](https://github.com/Xbotics-Embodied-AI-club/Xbotics-Embodied-Guide)
- Chinese README: [`README.md`](README.md)

## Online experience (local)

Core pages run in the browser with **no GPU, login, or API key**.

```bash
cd website
npm ci
npm run start
# http://127.0.0.1:5173
```

Suggested demos:

1. Home → drag the planar-arm target out of reach → read the failure hint → open L5 quiz  
2. Open the Agent lab from L19 → enable occlusion → watch retry / verification  

Details: [`website/README.md`](website/README.md)

## How to learn

Full guide (Chinese): [`docs/learning-guide.md`](docs/learning-guide.md) · site page `/guide`

1. Pick a route by background (beginner / vision / VLA / RL / VLN / Agent)  
2. Run a browser lab first (no GPU)  
3. Read `docs/`, then reproduce `code/` demos and write failure notes  

## Course entry

| Path | Content |
|------|---------|
| [`docs/learning-guide.md`](docs/learning-guide.md) | How to study this handbook |
| [`docs/SUMMARY.md`](docs/SUMMARY.md) | Full 21-lecture outline |
| Learning routes | Beginner · Vision · Data/VLA · RL · VLN · Robot Agent |
| Labs | Arm IK · PD control · Imitation sketch · Episode replay · Agent · Grid navigation |
| Stage projects | Control · Grasp · Policy learning · Navigation eval · Mobile manipulation |

Lecture manuscripts live under `docs/` and are the **single source of truth**. The website copies content into generated files and never writes back to the originals.

## Contribute

1. Claim a lecture in [`meta/status.md`](meta/status.md) / [`meta/contributors.md`](meta/contributors.md)  
2. Follow [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`docs/style-guide.md`](docs/style-guide.md)  
3. Keep hardware + simulation dual paths and failure reviews in each lecture  

## License

MIT — keep attribution when reusing community figures shared with Embodied-Guide.
