# ML2 - Labwork 4: Classification II

*14 December - 20 December 2026*

| Name | Student ID |
|---|---|
| Tran Mai Anh | 2410093 |
| Nguyen Van Khanh | 2410460 |

## I. Dataset 1. Dry Bean
### 1. Dataset and Preprocessing
- Data source: Dry Bean (https://archive.ics.uci.edu/dataset/602/dry+bean+dataset)
#### 1.1. Data characteristics
- Dataset size: 13611 instances, 16 features.
- Feature types: 

| Variable | Type |
|---|---|
| `Area`, `Perimeter`, `MajorAxisLength`, `MinorAxisLength`, `AspectRation`, `Eccentricity`, `ConvexArea`, `EquivDiameter`, `Extent`, `Solidity`, `roundness`, `Compactness`, `ShapeFactor1`, `ShapeFactor2`, `ShapeFactor3`, `ShapeFactor4` | Numerical features |
| `Class` | Categorical label, includes 7 classes |

#### 1.2. Data Preprocessing

| | Before | After |
|---|---|---|
| Missing values | 0 | 0 |
| Duplicate rows | 68 | 0 |
| **Total instances** | **13611** | **13543** |

Dry Bean dataset contained no missing values but existed 68 duplicate rows. These duplicates were removed before splitting to prevent the identical samples from appearing in different subsets, leaving 13543 instances.

### 2. Experimental Setup
- Data Splitting: this is used for both Decision Tree (DT) and Random Forest (RF)

| Subset | Number of Samples |
|---|---|
| Training | 10834 |
| Testing | 2709 |

- Random state: 25, this is just a random number to keep the model reproducible.

### 3. Decision Tree (DT)
The classification accuracy and classification error rate of Dry Bean testing set when applying DT are displayed below:

| Metric | Rate (%) |
|---|---|
| Classification accuracy | 89.37% |
| Classification error | 10.63% | 

The model achieved 100% training accuracy, compared with 89.37% test accuracy, this gap of 10.63% suggests overfitting. Its test performance will be verified in the next section when applying Random Forest (RF). The Decision Tree Observation of the first 3 levels is displayed as below:

![Decision Tree Observation of the first three levels](dt-observation.png)

As observed, the root node splits on `MajorAxisLength`, followed by splits on `ShapeFactor1` at the next level. These splits separate the samples into increasingly homogeneous groups.

### 4. Random Forest (RF)
With the same experimental setup as DT, RF constructed 100 Decision Trees. The result of accuracy score and majority voting on testing set were identical, which is given below, compared with DT:

| Model | Classification accuracy (%) | Classification error (%) | Missclassified samples |
|---|---|---|---|
| Decision Tree | 89.37% | 10.63% | 288 |
| Random Forest | 92.88% | 7.12% | 193 |

With the Misclassified samples of 193 out of 2709 samples, RF represented better performance than DT, improving 3.51%. These results indicate better generalization on the same test split.

### 5. Discussion

| | Random Forest (RF) | Decision Tree (DT) |
|---|---|---|
| Classification Performance | Higher test accuracy (92.88%), with 193 missclassified samples <br> Combining trees improved performance on test split | Lower test accuracy (89.37%), with 288 missclassified samples <br> The prediction depended on a single tree |
| Overfitting | Combining diverse trees helps reduce variance and the risk of overfitting, but does not eliminate it | 100% training accuracy vs 89.37% test accuracy suggests overfitting. The unrestricted tree reached depth 28 with 727 leaves |
| Model Interpretability | Harder to explain individual predictions because they aggregate votes from 100 trees | Explicit decision paths are easier to explain, although the large size of this tree makes full interpretation difficult |
| Computational Cost | Generally requires more computation and memory to train, store, and evaluate 100 trees; training can be parallelized | Generally requires less computation and memory because only one tree is trained and evaluated |