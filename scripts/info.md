# Setup scripts

[install_qwen_encoders.py](install_qwen_encoders.py) installs the text embedding table, vision encoder, tokenizer, and image settings used by the small-controller runner. It reads only the required byte ranges from the pinned Qwen checkpoint and checks their hashes before creating the final snapshot. See the [install command](../README.md#install-the-qwen-inputs).
