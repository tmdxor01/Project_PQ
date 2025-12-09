# python 3.10

# 프루닝 https://github.com/VainF/Torch-Pruning
# https://github.com/VainF/Torch-Pruning/wiki/4.-High%E2%80%90level-Pruners#what-is-high-level-pruner

# 모델 + 양자화 https://github.com/leimao/PyTorch-Static-Quantization/blob/main/cifar.py
# https://leimao.github.io/blog/PyTorch-Static-Quantization/

# 양자화 https://github.com/huggingface/optimum-quanto/tree/main


# Linux/WSL 환경
# wsl --install Ubuntu-22.04

# 가상환경 venv
# sudo apt update
# sudo apt install python3.10-venv
# python3 -m venv PQ
# cd PQ
# source bin/activate


# 설치 
# pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
# pip install torch_pruning
# pip install optimum-quanto
# sudo apt install build-essential
# sudo apt install python3-dev


# 실행 
# python resnet34_cifar10_int4.py


import os
import random

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision import datasets, transforms

import numpy as np

from resnet import resnet18

import torch_pruning as tp
import math

from optimum.quanto import quantize, qint2, qint4, qint8, qfloat8 
from optimum.quanto import freeze

# EPOCHS 설정
TRAIN_EPOCHS = 100
FINETUNE_EPOCHS = 30

PARA_PRUNING_RATIO = 0.9
PRUNING_RATIO = 1 - math.sqrt(1 - PARA_PRUNING_RATIO)

# WEIGHTS_DTYPE = qfloat8
# ACTIVATIONS_DTYPE = qfloat8
# supports int2, int4, int8 and float8 weights,
# supports int8 and float8 activations.
# activations에 qfloat8를 넣은게 성능 잘나옴


def set_random_seeds(random_seed=0):

    torch.manual_seed(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    random.seed(random_seed)


def prepare_dataloader(num_workers=8,
                       train_batch_size=128,
                       eval_batch_size=256):

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])

    train_set = torchvision.datasets.CIFAR10(root="data",
                                             train=True,
                                             download=True,
                                             transform=train_transform)

    test_set = torchvision.datasets.CIFAR10(root="data",
                                            train=False,
                                            download=True,
                                            transform=test_transform)

    train_sampler = torch.utils.data.RandomSampler(train_set)
    test_sampler = torch.utils.data.SequentialSampler(test_set)

    train_loader = torch.utils.data.DataLoader(dataset=train_set,
                                               batch_size=train_batch_size,
                                               sampler=train_sampler,
                                               num_workers=num_workers)

    test_loader = torch.utils.data.DataLoader(dataset=test_set,
                                              batch_size=eval_batch_size,
                                              sampler=test_sampler,
                                              num_workers=num_workers)

    return train_loader, test_loader


def evaluate_model(model, test_loader, device, criterion=None):

    model.eval()
    model.to(device)

    running_loss = 0
    running_corrects = 0

    for inputs, labels in test_loader:

        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)

        if criterion is not None:
            loss = criterion(outputs, labels).item()
        else:
            loss = 0

        running_loss += loss * inputs.size(0)
        running_corrects += torch.sum(preds == labels.data)

    eval_loss = running_loss / len(test_loader.dataset)
    eval_accuracy = running_corrects / len(test_loader.dataset)

    return eval_loss, eval_accuracy

def evaluate_model_fp16(model, test_loader, device, criterion=None):

    model.eval()
    model.to(device)

    running_loss = 0
    running_corrects = 0

    for inputs, labels in test_loader:

        inputs = inputs.to(device).half()
        labels = labels.to(device)

        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)

        if criterion is not None:
            loss = criterion(outputs, labels).item()
        else:
            loss = 0

        running_loss += loss * inputs.size(0)
        running_corrects += torch.sum(preds == labels.data)

    eval_loss = running_loss / len(test_loader.dataset)
    eval_accuracy = running_corrects / len(test_loader.dataset)

    return eval_loss, eval_accuracy


def train_model(model,
                train_loader,
                test_loader,
                device,
                learning_rate=1e-1,
                num_epochs=1):

    criterion = nn.CrossEntropyLoss()

    model.to(device)

    optimizer = optim.SGD(model.parameters(),
                          lr=learning_rate,
                          momentum=0.9,
                          weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer,
                                                     milestones=[100, 150],
                                                     gamma=0.1,
                                                     last_epoch=-1)

    # Evaluation
    model.eval()
    eval_loss, eval_accuracy = evaluate_model(model=model,
                                              test_loader=test_loader,
                                              device=device,
                                              criterion=criterion)
    print("Epoch: {:02d} | Eval Loss: {:.3f} | Eval Acc: {:.3f}".format(
        -1, eval_loss, eval_accuracy))

    for epoch in range(num_epochs):

        # Training
        model.train()

        running_loss = 0
        running_corrects = 0

        for inputs, labels in train_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            # zero the parameter gradients
            optimizer.zero_grad()

            # forward + backward + optimize
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # statistics
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        train_loss = running_loss / len(train_loader.dataset)
        train_accuracy = running_corrects / len(train_loader.dataset)

        # Evaluation
        model.eval()
        eval_loss, eval_accuracy = evaluate_model(model=model,
                                                  test_loader=test_loader,
                                                  device=device,
                                                  criterion=criterion)

        # Set learning rate scheduler
        scheduler.step()

        print(
            "Epoch: {:03d} | Train Loss: {:.3f} | Train Acc: {:.3f} | Eval Loss: {:.3f} | Eval Acc: {:.3f}"
            .format(epoch, train_loss, train_accuracy, eval_loss,
                    eval_accuracy))

    return model


def calibrate_model(model, loader, device=torch.device("cpu:0")):

    model.to(device)
    model.eval()

    for inputs, labels in loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        _ = model(inputs)



def save_model(model, model_dir, model_filename):

    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    model_filepath = os.path.join(model_dir, model_filename)
    torch.save(model.state_dict(), model_filepath)


def load_model(model, model_filepath, device):

    model.load_state_dict(torch.load(model_filepath, map_location=device))

    return model


def create_model(num_classes=10):

    model = resnet18(num_classes=num_classes, pretrained=False)

    return model


# Pruning
def pruning(model, example_inputs, ratio = PRUNING_RATIO):

    imp = tp.importance.MagnitudeImportance(p=2)

    ignored_layers = []
    for m in model.modules():
        if isinstance(m, torch.nn.Linear) and m.out_features == 10: 
            ignored_layers.append(m)

    iterative_steps = 5 #점진적 프루닝
    pruner = tp.pruner.MagnitudePruner(
        model,
        example_inputs,
        importance=imp,
        iterative_steps=iterative_steps,
        pruning_ratio=ratio, #프루닝 비율
        ignored_layers=ignored_layers,
    )

    base_macs, base_nparams = tp.utils.count_ops_and_params(model, example_inputs)# 연산량, 파라미터 수
    for i in range(iterative_steps):
        if isinstance(imp, tp.importance.MagnitudeImportance):
            loss = model(example_inputs)[0].sum() 
            loss.backward()

        pruner.step()
        macs, nparams = tp.utils.count_ops_and_params(model, example_inputs)

# ----------main----------
def main():

    random_seed = 0
    num_classes = 10


    cuda_device = torch.device("cuda:0")
    cpu_device = torch.device("cpu:0")

    print("CUDA Available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("CUDA Device:", torch.cuda.get_device_name(0))
    else:
        print("No CUDA-compatible GPU found.")


    model_dir = "saved_models"
    model_filename = "resnet18.pt"
    pruned_model_filename = f"resnet18_pruned_{PARA_PRUNING_RATIO}.pt"
    quantized_model_filename = f"resnet18_quantized_{PARA_PRUNING_RATIO}_16bit.pt"
    model_filepath = os.path.join(model_dir, model_filename)
    pruned_model_filepath = os.path.join(model_dir, pruned_model_filename)
    quantized_model_filepath = os.path.join(model_dir, quantized_model_filename)

    set_random_seeds(random_seed=random_seed)

    # Create an untrained model.
    model = create_model(num_classes=num_classes)

    train_loader, test_loader = prepare_dataloader(num_workers=8, train_batch_size=128, eval_batch_size=256)

    # Train
    
    print(f"\n{' Train ':=^40}")
    """
    model = train_model(model=model,
                        train_loader=train_loader,
                        test_loader=test_loader,
                        device=cuda_device,
                        learning_rate=1e-1,
                        num_epochs=TRAIN_EPOCHS)
    
    save_model(model=model, model_dir=model_dir, model_filename=model_filename)
    """
    model = load_model(model=model,
                       model_filepath=model_filepath,
                       device=cuda_device)
    
    print(f"\n{' Before Pruning ':=^40}")
    original_size_mb = os.path.getsize(model_filepath) / (1024 ** 2)
    print(f"Original model size: {original_size_mb:.2f} MB")
    _, Original_model_accuracy = evaluate_model(model=model, test_loader=test_loader, device=cuda_device, criterion=None)
    print('Original model accuracy: %.2f%%' % (Original_model_accuracy*100))

    # 원하는 용량 물어보기
    print(f"\n{'':=^40}")
    print(f"현재 모델의 용량은 {original_size_mb:.2f} MB 입니다.")
    #user_size = float(input("경량화 모델의 목표 용량은 몇 MB 인가요? "))
    #user_size = user_size * 4
    
    # 최종 용량 임의로 5MB로 설정했습니다.
    user_size = 5*4

    # global PARA_PRUNING_RATIO
    # global PRUNING_RATIO
    # PARA_PRUNING_RATIO = 1 - (user_size/original_size_mb) #실제 용량 변화
    # PRUNING_RATIO = 1 - math.sqrt(1 - PARA_PRUNING_RATIO)

    # TP에서 pruning_ratio는 채널/차원의 프루닝 비율을 의미.
    # 실제 파라미터 프루닝 비율 = 1 − (1 − pruning_ratio)^2
    # 따라서, 51%의 파라미터를 제거하려면, pruning_ratio=0.30을 사용


    # ---------- L2 Structured Pruning----------
    print(f"\n{' L2 Structured Pruning ':=^40}")
    example_inputs = torch.randn(1, 3, 32, 32).to(cuda_device)
    pruning(model, example_inputs, PRUNING_RATIO)

    # ----------fine-tuning----------
    print(f"\n{' fine-tuning ':=^40}")

    model = train_model(model=model, 
                        train_loader=train_loader,
                        test_loader=test_loader,
                        device=cuda_device,
                        learning_rate=1e-1,
                        num_epochs=FINETUNE_EPOCHS)

    save_model(model=model, model_dir=model_dir, model_filename=pruned_model_filename)
    model = load_model(model=model,
                       model_filepath=pruned_model_filepath,
                       device=cuda_device)
    
    # 프루닝 이후 모델 크기 출력
    print(f"\n{' After Pruning ':=^40}")
    pruned_size_mb = os.path.getsize(pruned_model_filepath) / (1024 ** 2)
    print(f"Pruned model size: {pruned_size_mb:.2f} MB")
    _, Pruned_model_accuracy = evaluate_model(model=model, test_loader=test_loader, device=cuda_device, criterion=None)
    print('Pruned model accuracy: %.2f%%' % (Pruned_model_accuracy*100))


    # ----------Quantization---------- 
    print(f"\n{' Quantization ':=^40}")
    # Move the model to CPU
    model.to(cuda_device)
    model.eval()

    """
    quantize(model, weights=WEIGHTS_DTYPE, activations=ACTIVATIONS_DTYPE)
    freeze(model)
    """
    quantized_model = model.half() # 16bit
    save_model(model=quantized_model, model_dir=model_dir, model_filename=quantized_model_filename)


    # 양자화 이후 모델 크기 출력
    print(f"\n{' After Quantization ':=^40}")
    Quantized_size_mb = os.path.getsize(quantized_model_filepath) / (1024 ** 2)
    print(f"Quantized model size: {Quantized_size_mb:.2f} MB")
    _, Quantized_model_accuracy = evaluate_model_fp16(model=quantized_model, test_loader=test_loader, device=cuda_device, criterion=None)
    print('Quantized model accuracy: %.2f%%' % (Quantized_model_accuracy*100))


    # 결과
    print(f"\n{' resnet18 - CIFAR10 결과 ':=^40}")
    print(f"프루닝: {PARA_PRUNING_RATIO} | 16-bit 양자화 ")
    print(f"Original model size: {original_size_mb:.2f} MB")
    print('Original model accuracy: %.3f%%' % (Original_model_accuracy*100))

    print(f"\nPruned model size: {pruned_size_mb:.2f} MB")
    print('Pruned model accuracy: %.3f%%' % (Pruned_model_accuracy*100))

    print(f"\nQuantized model size: {Quantized_size_mb:.2f} MB")
    print('Quantized model accuracy: %.3f%%' % (Quantized_model_accuracy*100))


if __name__ == "__main__":

    main()
