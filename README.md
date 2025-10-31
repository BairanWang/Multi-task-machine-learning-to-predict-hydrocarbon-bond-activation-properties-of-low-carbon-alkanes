# MLP
```python train.py --model mlp --lr 1e-4 --epoch 500```

# Transformer
```python train.py --model encoder --lr 1e-4 --epoch 500 --num_layers 5 --hidden_size 128```
![Alt text](image-1.png)

# InteractionTransformer
```python train.py --model interaction --lr 1e-4 --epoch 2000 --num_layers 5 --hidden_size 128```

# Result
![Alt text](image.png)

| Model  |  MSE  |  R2  |
| ------ | ----- | ------ |
|  MLP   |   0.26  |  0.47 |
| Transformer | 0.15 |  0.70 |

| Interaction | 0.05 | 0.90 |
