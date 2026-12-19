# Third-Party Notices

This repository builds upon and incorporates code from the following open-source projects:

## 1. LingBot-VLA (`Robbyant/lingbot-vla`)

- **Source**: https://github.com/Robbyant/lingbot-vla
- **License**: Apache License, Version 2.0 (see `LICENSE`)
- **Scope**: Core VLA model architecture, distributed FSDP2 training loop, checkpointing, and deployment utilities under `lingbotvla/`, `tasks/`, `deploy/`, `configs/`, and `scripts/`.

## 2. LingBot-Touch (`Robbyant/lingbot-touch`)

- **Source**: https://github.com/Robbyant/lingbot-touch (vendored at commit `c6268dd`)
- **License**: Apache License, Version 2.0 (see `third_party/lingbot_touch/LICENSE`), with upstream portions derived from Meta Platforms, Inc. and affiliates under the MIT License (see `third_party/lingbot_touch/THIRD_PARTY_NOTICES.md`).
- **Scope**: Frozen tactile encoder inference and reference taxel geometry under `third_party/lingbot_touch/`.
