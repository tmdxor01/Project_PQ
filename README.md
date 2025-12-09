# 캡스톤 디자인
Model(Hardware) Fitting and Optimization with Pruning, Quantization

## 설치
```bash
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install torch_pruning
pip install optimum-quanto
sudo apt install build-essential
sudo apt install python3-dev
```

## 참고자료

### 프루닝
- https://github.com/VainF/Torch-Pruning 
- https://github.com/VainF/Torch-Pruning/wiki/4.-High%E2%80%90level-Pruners#what-is-high-level-pruner 

### 모델 + 양자화
- https://github.com/leimao/PyTorch-Static-Quantization/blob/main/cifar.py 
- https://leimao.github.io/blog/PyTorch-Static-Quantization/ 

### 양자화
- https://github.com/huggingface/optimum-quanto/tree/main
