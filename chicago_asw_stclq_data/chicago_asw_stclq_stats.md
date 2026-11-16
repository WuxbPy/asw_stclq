# 芝加哥犯罪数据 ASW-STCLQ 输入集 描述性统计

## 1. 样本流转

- 原始记录数：7,842,937
- 清洗后保留：826,073（保留率 10.53%）
- 过滤明细：{'missing_coord': 88022, 'type_filtered': 1131156, 'year_filtered': 5797568, 'out_of_range': 118}

## 2. 犯罪类型分布（9 类，FBI 标准）

| type_id | 类型 | 计数 | 占比 |
|---|---|---|---|
| 1 | Homicide | 5,350 | 0.65% |
| 2 | Criminal Sexual Assault | 12,857 | 1.56% |
| 3 | Robbery | 75,812 | 9.18% |
| 4 | Aggravated Assault | 48,526 | 5.87% |
| 5 | Aggravated Battery | 62,577 | 7.58% |
| 6 | Burglary | 84,476 | 10.23% |
| 7 | Theft | 439,646 | 53.22% |
| 8 | Motor Vehicle Theft | 93,144 | 11.28% |
| 9 | Arson | 3,685 | 0.45% |

类型不均衡：最大类 `Theft`，最大/最小类比 ≈ 119.3，Theil 指数 = 0.679537。

## 3. 属性分布

- 未知小时(-1)记录数：0

**地点类型分布**

| 地点类型 | 计数 | 占比 |
|---|---|---|
| street | 307,823 | 37.26% |
| residence | 227,816 | 27.58% |
| commercial | 149,399 | 18.09% |
| other | 58,847 | 7.12% |
| parking | 56,080 | 6.79% |
| transit | 18,217 | 2.21% |
| school | 7,891 | 0.96% |

Arrest：true = 78,099（9.45%）；Domestic：true = 59,313（7.18%）

## 4. 类型内属性变异（验证属性独立于类型）

各类型的案发地点分布（Top5），用于说明属性在同类型内部仍有显著变异：

- **Homicide**：street 61%、other 18%、residence 14%、commercial 3%、parking 3%
- **Criminal Sexual Assault**：residence 63%、other 14%、street 11%、commercial 6%、parking 4%
- **Robbery**：street 66%、commercial 12%、residence 7%、transit 5%、parking 5%
- **Aggravated Assault**：street 46%、residence 35%、commercial 8%、parking 5%、other 3%
- **Aggravated Battery**：street 47%、residence 37%、commercial 5%、other 4%、parking 4%
- **Burglary**：residence 78%、commercial 13%、other 7%、street 1%、school 1%
- **Theft**：street 29%、commercial 27%、residence 23%、other 9%、parking 8%
- **Motor Vehicle Theft**：street 76%、parking 11%、residence 6%、other 3%、commercial 3%
- **Arson**：residence 40%、street 22%、parking 22%、other 8%、commercial 6%

**各类型 Arrest 率**：Homicide 36.7%；Criminal Sexual Assault 9.1%；Robbery 7.8%；Aggravated Assault 20.4%；Aggravated Battery 16.7%；Burglary 5.1%；Theft 8.8%；Motor Vehicle Theft 5.9%；Arson 9.5%

**各类型 Domestic 率**：Homicide 6.4%；Criminal Sexual Assault 23.5%；Robbery 1.9%；Aggravated Assault 28.2%；Aggravated Battery 30.6%；Burglary 1.9%；Theft 4.2%；Motor Vehicle Theft 1.4%；Arson 6.2%

## 5. 空间特征

- 唯一坐标数：275,478（唯一坐标率 33.35%）
- 平均每坐标承载记录：3.0
- 坐标范围：经度 [-87.9397, -87.5245]，纬度 [41.6446, 42.0227]

## 6. 时间特征

- 周期粒度：quarter，期数：32

| 年份 | 记录数 |
|---|---|
| 2015 | 103,229 |
| 2016 | 115,268 |
| 2017 | 116,198 |
| 2018 | 111,751 |
| 2019 | 104,617 |
| 2020 | 83,930 |
| 2021 | 82,701 |
| 2022 | 108,379 |
