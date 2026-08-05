# 华为难题5：基于4Mic端侧设备麦阵的近场定距拾音增强优化方案

## 目录

1.  当前方案总结与问题定位
2.  核心技术路线调整
3.  新方案总体架构
4.  数据重新组织方案
5.  Distance Conditioned Target Extraction模型设计
6.  TF-GridNet代码修改方案
7.  Loss函数优化
8.  训练策略与参数配置
9.  模型结构图
10. 训练命令
11. 14天实施计划
12. 风险分析与预期指标

------------------------------------------------------------------------

# 1. 当前方案总结与问题定位

## 1.1 当前已有资源

-   4mic手机阵列真实录音
-   真人单人数据约6小时
-   距离：
    -   0.5m
    -   1m
    -   1.5m
    -   3m
-   GPU：
    -   RTX4050

当前已经完成：

-   TF-GridNet模型搭建
-   真人数据混合训练
-   SNRLP Loss训练
-   SI-SDR评估
-   干扰抑制评估

## 1.2 当前最佳结果

  指标             华为要求   当前结果
  ---------------- ---------- ----------
  SI-SDR提升       ≥10dB      3.75dB
  SI-SDR≥8dB比例   ≥80%       约19%
  干扰抑制         \>25dB     4.47dB
  参数量           ≤20M       0.5M

------------------------------------------------------------------------

# 2. 当前路线失败原因

## 2.1 本质任务理解错误

当前：

    多通道语音分离

目标：

    自动找到目标人声

但是华为任务：

    根据距离选择目标声源

属于：

    Distance Conditioned Target Extraction

不是传统Blind Separation。

------------------------------------------------------------------------

# 3. 新技术路线

## 原方案

    4mic mixture

          |

     TF-GridNet

          |

     estimated speech

问题：

模型不知道：

"我要哪个距离的人"

------------------------------------------------------------------------

## 新方案

                 Distance Embedding
                        |
                        |
    4 Mic Waveform ---- Spatial Encoder
                        |
                        |
                  TF-GridNet Backbone
                        |
                        |
                 FiLM Conditioning
                        |
                        |
                  Mask Estimation
                        |
                        |
                 Target Speech

核心：

加入距离条件。

------------------------------------------------------------------------

# 4. 数据重新设计

## 4.1 当前错误数据方式

    0.5m speaker
    +
    3m speaker

    =

    mixture

模型学习：

最大能量目标。

------------------------------------------------------------------------

## 4.2 新数据格式

每个训练样本：

输入：

    mixture:
    mic1
    mic2
    mic3
    mic4

条件：

    target_distance

    0.5m
    1m
    1.5m
    3m

输出：

    target speaker waveform

------------------------------------------------------------------------

## 样本示例

  Mixture   Distance ID   Target
  --------- ------------- -------------
  0.5m+3m   0             0.5m speech
  1m+3m     1             1m speech
  1.5m+3m   2             1.5m speech

------------------------------------------------------------------------

# 5. 模型结构设计

## 5.1 输入特征

替换：

原始：

    STFT(4mic)

新增：

    Magnitude

    +

    IPD

    +

    ILD

    +

    Distance Embedding

输入channel:

    4 + 6 + 6 = 16 channel

------------------------------------------------------------------------

# 6. TF-GridNet代码修改

## 6.1 Dataset修改

文件：

    dataset.py

增加：

``` python
return {
    "mixture": mixture,
    "target": target,
    "distance_id": distance_id
}
```

------------------------------------------------------------------------

# 6.2 Distance Encoder

新增：

``` python
class DistanceEmbedding(nn.Module):

    def __init__(self,num_distance=4,dim=32):
        super().__init__()

        self.embedding = nn.Embedding(
            num_distance,
            dim
        )

    def forward(self,x):

        return self.embedding(x)
```

输出：

    distance vector [B,32]

------------------------------------------------------------------------

# 6.3 FiLM模块

新增：

``` python
class FiLM(nn.Module):

    def __init__(self,dim,cond_dim):

        super().__init__()

        self.gamma = nn.Linear(
            cond_dim,
            dim
        )

        self.beta = nn.Linear(
            cond_dim,
            dim
        )


    def forward(self,x,d):

        gamma=self.gamma(d)
        beta=self.beta(d)

        return gamma.unsqueeze(-1).unsqueeze(-1)*x+beta.unsqueeze(-1).unsqueeze(-1)
```

作用：

不同距离产生不同增强策略。

------------------------------------------------------------------------

# 6.4 TFGridNet Forward修改

原：

``` python
x = encoder(mixture)

x = tfgridnet(x)
```

修改：

``` python
x = spatial_encoder(mixture)

d = distance_encoder(distance_id)


x = tfgridnet(
        x,
        condition=d
)


mask = decoder(x)

output = mixture * mask
```

------------------------------------------------------------------------

# 7. Loss优化

## 当前

    Loss=SNRLP

问题：

只关注目标提升。

------------------------------------------------------------------------

## 新Loss

总Loss：

    Loss=

    L_sisdr

    +

    0.5 L_interference

    +

    0.1 L_distance

------------------------------------------------------------------------

## 7.1 SI-SDR Loss

保持：

``` python
loss_sisdr = -si_sdr(
    estimate,
    target
)
```

------------------------------------------------------------------------

## 7.2 干扰抑制Loss

新增：

``` python
loss_interf = torch.mean(
    (estimate-interference)**2
)
```

目的：

减少远距离speaker残留。

------------------------------------------------------------------------

## 7.3 Distance辅助Loss

增加分类头：

``` python
distance_head
```

输出：

    0.5/1/1.5/3m

Loss：

``` python
loss_distance = CrossEntropy(
    pred_distance,
    distance_id
)
```

------------------------------------------------------------------------

# 8. 数据增强策略

## 目标

从6小时数据扩展训练量。

## 方法

随机：

SNR:

    -10dB ~ 20dB

距离组合：

    0.5 + 3m

    1 + 3m

    1.5 + 3m

生成：

    >100k training pairs

------------------------------------------------------------------------

# 9. 模型结构图


                     distance_id

                         |

                 Distance Embedding

                         |

                         v


    mic1 ┐
    mic2 ├── STFT ── Spatial Encoder
    mic3 ┤
    mic4 ┘

                         |

                         v


                  IPD / ILD Fusion


                         |

                         v


                  TF-GridNet Blocks

                         |

                         |

                  FiLM Conditioning

                         |

                         v


                  Mask Decoder


                         |

                         v


                  Target Speech

------------------------------------------------------------------------

# 10. 推荐训练配置

## RTX4050配置

batch:

    4~8

precision:

    AMP FP16

optimizer:

    AdamW

learning rate:

    1e-4

epochs:

    80

参数：

    2M~5M

------------------------------------------------------------------------

# 11. 训练命令

## 第一阶段

数据检查：

``` bash
python train_distance.py \
--mode prepare_data
```

------------------------------------------------------------------------

## 主训练

``` bash
python train_distance.py \
--epochs 80 \
--batch_size 8 \
--lr 1e-4 \
--use_distance_embedding \
--loss sisdr_interf_distance
```

------------------------------------------------------------------------

## 继续训练

``` bash
python train_distance.py \
--resume runs/best.pt \
--epochs 40
```

------------------------------------------------------------------------

## 评估

``` bash
python train_distance.py \
--evaluate \
--checkpoint runs/best.pt
```

输出：

    SI-SDRi

    Interference Suppression

    Distance Accuracy

    Latency

    Params

------------------------------------------------------------------------

# 12. 14天实施计划

## Day1-2

完成：

-   Dataset重构
-   distance label

## Day3-5

完成：

-   Distance embedding
-   FiLM
-   新模型训练

## Day6-8

完成：

-   interference loss
-   数据增强

## Day9-11

模型优化：

-   block数量调整
-   attention

## Day12

真实数据测试

## Day13-14

端侧优化：

-   ONNX
-   INT8
-   延迟测试

------------------------------------------------------------------------

# 13. 预期效果

预计：

当前：

    SI-SDRi 3.75dB

优化后：

    8~12dB

干扰抑制：

    4dB

    ↓

    15~25dB

------------------------------------------------------------------------

# 最终结论

4mic手机近场定距拾音不能继续按照普通语音分离优化。

正确方向：

    Speech Separation

    ↓

    Distance Conditioned Target Extraction

核心升级：

1.  距离条件输入
2.  FiLM动态调制
3.  干扰抑制Loss
4.  真人数据扩增

该路线更加符合华为题目中：

"小阵列、近场、定距拾音增强"

的实际需求。
