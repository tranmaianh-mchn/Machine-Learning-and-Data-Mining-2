# ML2 - Labwork 3: Classification

*3 December - 9 December 2026*

| Name | Student ID |
|---|---|
| Tran Mai Anh | 2410093 |
| Nguyen Van Khanh | 2410460 |

## I. K-nearest neighbor classification (k-NN)
### 1. Dataset 1. Dry Bean
- Data source: [Dry Bean](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset)
#### 1.1. Data characteristics
- Dataset size: 13611 instances, 16 features.
- Feature types: 

| Variable | Type |
|---|---|
| `Area`, `Perimeter`, `MajorAxisLength`, `MinorAxisLength`, `AspectRation`, `Eccentricity`, `ConvexArea`, `EquivDiameter`, `Extent`, `Solidity`, `roundness`, `Compactness`, `ShapeFactor1`, `ShapeFactor2`, `ShapeFactor3`, `ShapeFactor4` | Numerical features |
| `Class` | Categorical label, includes 7 classes |

**Data Preprocessing**

| | Before | After |
|---|---|---|
| Missing values | 0 | 0 |
| Duplicate rows | 68 | 0 |
| **Total instances** | **13611** | **13543** |

Dry Bean dataset contained no missing values but existed 68 duplicate rows. These duplicates were removed before splitting to prevent the identical samples from appearing in different subsets, leaving 13543 instances.

**Dry Bean Class Distribution after removing duplicate rows**

After removing duplicate rows, the class distribution was observed as below:

![Class Distribution](figures/class-distribution.png)

[caption] Class Distribution of Dry Bean dataset after duplicate removal

The class distribution was imbalanced, with DERMASON (26.18%) accounting for the largest proportion and BOMBAY (3.85%) the smallest. Therefore, stratified splitting was used to divide the dataset into training, validation, and test sets while keeping approximately the same class proportion across subsets.


#### 1.2. Experimental Protocol
- Input: 16 numerical features, target is `Class`.
- The cleaned dataset was split into 60% training, 20% validation, and 20% testing. The number of instances in each subset is shown below.

| Subset | No. of instances |
|---|---|
| Training | 8125 | 
| Validation | 2709 |
| Testing | 2709 | 

- Use sklearn library: `KNeighborsClassifier`, `accuracy_score`, `StandardScaler`.
- Random state = 35 was used to ensure reproducibility of the data splits. Stratified splitting was applied to preserve the class proportions across subsets.
- Initial experiments used $k = 1,...,10$, Euclidean distance and uniform voting weights.
- The validation set was used to compare different values of $k$ on unscaled, standardized data, and PCA/SVD-transformed data.
- Metrics: validation accuracy, classification error, with $error = 1 - accuracy$.
- Test set was used in model evaluation after hyperparameter selection.

#### 1.3. k-NN Performance before and after feature standardization
- `StandardScaler` was used to standardize each feature using the training set's mean and standard deviation. The scaler was fitted only on the training set, then was used to transform both the training and validation sets to avoid data leakage.
- k-NN was fitted on training set, then evaluated on validation set. The validation errors before and after standardization are shown below.
![k-NN combine](figures/knn-combine.png)

[caption] Validation error of k-NN before and after standardization.

Before standardization, the validation error ranged from 27.13% to 30.31%. As observed, increase the value of $k$ did not consistently reduce error because the lowest value belonged to $k=1$.

After Data Standardization, the validation error ứa substaintially lower for all tested values of $k$. (eg $k=5$, the error decreased from 28.61% to 7.86%). In addition, for $k=5$ to $k=10$, the validation error showed a slight decrease, between 7.57% and 7.90%. The lowest error was 7.57%, achieved at both $k=9$ and $k=10$.

$\rightarrow$ Without standardization, features with larger numerical ranges can dominate Euclidean distances (`Area`, `ConvexArea`). Therefore, standardization places the features on comparable scales, allowing smaller-scale features to contribute more effectively to neighbor selection.

#### 1.4. k-NN Performance on PCA-projected Data
PCA was applied to the 16 standardized features to retain at least 95% of the total variance. It was fitted on the training set, then used to transform both the training and validation sets. There only 4 principal components were retained, which accounted for 95.04% of total variance. k-NN then was used to test on that PCA applied with the same initial configuration of $k$ from 1 to 10, Euclidean distance, and uniform weights. The validation error are shown below:

![Validation error of k-NN on PCA-projected data](figures/knn-pca.png)

After applying PCA, the validation error fluctuated when $k$ increased. The best performance was at $k=7$ with validation error = 11.44% and an accuracy = 88.56%, corresponding to 310 misclassified samples out of 2709. Compared with the full standardized data at the same $k$, the error increased from 7.75% to 11.44%

PCA selects directions based on high variance instead of using class labels. The discarded components may contain information for distinguishing bean types, which may affect the distance of neighbors. Therefore, keep as much variance as possible does not mean keep the original classification quality.

#### 1.5. k-NN Performance on SVD-projected data
`TruncatedSVD` was applied to the 16 standardized features. To compare with PCA, 4 components were selected to match the dimensionality of the PCA representation, retaining of 95.04% of total variance. SVD was fitted on the training set and used to transform both the training and validation sets, with a random state of 35. k-NN was then evaluated using the same configuration as in the PCA experiment.

![Validation error of k-NN on SVD-projected data](figures/knn-svd.png)

As observed, SVD and PCA produced identical validation accuracy and error rates for all values of $k$. The best performance was obtained at $k=7$, with an accuracy of 88.56% and error of 11.44%. The identical results can be explained by the preprocessing step. Although `TruncatedSVD` does not center the data internally, the input had already been centered by `StandardScaler`. With the same number of retained components, PCA and `TruncatedSVD` therefore produce equivalent projection spaces up to numerical differences, leading to the same k-NN performance in this experiment.

$\rightarrow$ Reducing the dimensionality from 16 to 4 features preserved 95.04% of the variance but reduced classification accuracy. As with PCA, some useful information for distinguishing the classes may have been lost during dimensionality reduction.

#### 1.6. K-fold Cross-validation
The training and validation sets were combined into a development set of 10834 samples. Five-fold stratified cross-validation was performed with shuffling and a random state of 35. A pipeline containing `StandardScaler` and k-NN ensured that the scaler was fitted on;y on the training portion of each fold. The remaining 2709 test samples were reserved for final evaluation.

After running $k$ neighbors from 1 to 20, with the voting weights are uniform and distance, and distance metric chosen were Euclidean and Manhattan, the selected configuration was displayed below:

| Selected configuration | Mean CV accuracy (%) | Mean CV error (%) |
|---|---|---|
| $k=16$, distance weights, Euclidean distance | 92.40 | 7.60 |

Then, the model was fit on that combination training and validation set and evaluated on test set with the test accuracy of 92.62%, counting for 7.38% error, corresponding to 200 out of 2709 misclassifiedd instances.

#### 1.7. Leave-One-Out Cross-Validation (LOOCV) and comparison
In this method, the selected configuration for 5-fold was applied the same for this LOOCV. Each fit pipeline turn train 10833 instances to test the remaining 1 instance. The comparison results between LOOCV and 5-fold CV are shown below.

| Evaluation method | Accuracy (%) | Classification error (%) |
|---|---|---|
| 5-fold CV | 92.40 | 7.60 |
| LOOCV | 92.40 | 7.60 |
| Test set | 92.62 | 7.38 |

As observed, LOO and 5-fold CV produced the same scores when rounded to two decimal places. Since the configuration was selected using the same development data, the LOO result was not independent of hyperparameter selection. The separate test set provided the final evaluation.

## II. Support Vector Machine (SVM) Classification
### 1. Dataset 1. Dry Bean
The figure below represented class distribution 2D, with PC1 and PC2 explain 81.82% of the total variance.

![Class distribution](figures/pca-2d.png)

Overall, the classes do not appear fully linearly separable in this 2D projection. However, this does not establish whether they are linearly separable in the original 16-dimensional space. As shown from the diagram, BOMBAY forms a clearly separated group; whereas, HOROZ and SEKER are relatively distinct, although some overlap remains at their boundaries. The considerable overlap occurs between BARBUNYA and CALI, and between DERMASON and SIRA. 

#### 1.1. Apply SVM with Different kernels
In this dataset, we used Linear, Polynomial, and RBF kernels. While the linear kernel produces linear decision boundaries in the feature space and is used to evaluate the classification ability in linear model, the polynomial kernel allows non-linear decision boundaries by capturing the polynomial interactions between features, with the `degree` determines the polynomial order. The RBF kernel is used to measure the similarity based on the instances' distance, with the use of `gamma` to adjust the range of each instance's influence.

**Experimental Setup:**

| | |
|---|---|
| Standardized numerical features | 16 |
| Training set | 8125 instances | 
| Validation set | 2709 instances |
| Initial configuration | All 3 kernels: $C = 1$<br> Polynomial and RBF: gamma="scale" <br> Polynomial: $degree = 3$, $coef0 = 0$ |
| Evaluation metrics | validation accuracy, classification error, macro F1 |

The scaler was fitted only on the training set and then used to transform both the training and validation sets. The output comparison is shown below

[caption] Validation performance of SVM classifiers with different kernels.

| Kernel | Validation accuracy (%) | Validation error (%) | Macro F1 (%) | Misclassified samples |
| --- | --- | --- | --- | --- |
| Linear | 92.14 | 7.86 | 93.50 | 213 |
| Polynomial | 90.25 | 9.75 | 91.69 | 264 |
| RBF | 92.73 | 7.27 | 94.05 | 197 |

As observed, RBF achieved the highest accuracy (92.73%) and macro F1 (94.05%), accounted for 197 misclassified samples. The closely behind RBF is Linear SVM, with an accuracy of 92.14% and 213 misclassified samples. Polynomial SVM obtained the lowest accuracy (90.25%) under the tested configuration. However, these results depend on the initial hyperparameter settings. Cross-validation was therefore used in the next experiment to select suitable settings for each kernel.

#### 1.2. The use of cross-validation to select suitable parameter settings
In this part, we combined the training and validation set, account for 10834 samples and keep the remaining 2709 samples for test set. Therefore, the hyperparameter search spcae for SVM classifiers are shown below. Here, C adjusts the margin violation penalty; gamma adjusts the range of influence of the sample for RBF; degree is polynomial.

[caption] Best hyperparameter settings and 5-fold cross-validation performance for each SVM kernel

| Kernel | Best C | Best gamma | Best degree | Mean CV accuracy (%) | Mean CV macro F1 (%) |
|---|---:|---|---:|---:|---:|
| Linear | 100 | — | — | 92.56 | 93.73 |
| Polynomial | 100 | 0.1 | 2 | 92.93 | 94.05 |
| RBF | 10 | scale | — | 93.03 | 94.19 |

With the above settings, the graphs below demonstrate the effects of C and gamma:

![Effects of C and gamma on mean 5-fold CV accuracy](figures/svm-kernels.png)

It is observed that Linear SVM was relatively insensitive to C within the tested range, with mean CV accuracy varying from approximately 92.42% to 92.56%. For the degree-2 polynomial kernel, accuracy increased strongly with C when gamma = 0.01. With gamma = "scale" or 0.1, performance largely plateaued from C = 10 onward. For RBF, gamma = "scale" and 0.1 achieved their highest CV accuracy around C = 10, followed by a decrease at C = 100. With gamma = 0.01, accuracy increased throughout the tested range. These results show that larger C or gamma values do not necessarily improve performance; their effects depend on the combination of parameters The selected configuration was RBF with C = 10 and gamma = "scale", achieving a mean CV accuracy of 93.03%.

#### 1.3. Test Performance and Error Analysis
RBF SVM achieved the highest mean CV accuracy among the 3 kernels, so it was chosen for final evaluation on the test set. With the same configuration of RBF setting in the previous part, the evaluation metrics and their results are displayed below:

| Metric | Test score (%) |
| --- | --- |
| Accuracy | 93.28 |
| Classification error | 6.72 |
| Macro precision | 94.55 |
| Macro recall | 94.11 |
| Macro F1 | 94.31 |

The RBF SVM achieved a test accuracy of 93.28%, misclassifying 182 out of 2709 samples. This was close to its mean CV accuracy of 93.03%. Macro-averaged metrics were also reported to give equal weight to each class despite differences in class size. The following table presents precision, recall, F1-score, and support for each class.

| Class | Precision (%) | Recall (%) | F1 (%) | Test samples |
|---|---:|---:|---:|---:|
| BARBUNYA | 96.00 | 90.57 | 93.20 | 265 |
| BOMBAY | 100.00 | 100.00 | 100.00 | 104 |
| CALI | 92.35 | 96.32 | 94.29 | 326 |
| DERMASON | 91.42 | 94.64 | 93.00 | 709 |
| HOROZ | 96.47 | 95.43 | 95.95 | 372 |
| SEKER | 96.75 | 95.32 | 96.03 | 406 |
| SIRA | 88.89 | 86.53 | 87.69 | 527 |

It can be easily seen that BOMBAY class achieved the highest precision, recall, and F1-score, whereas SIRA obtained the lowest scores. The other classes have the value of F1 score of at least 93%, indicating that the classification quality is high, but performance varied across classes. The confusion matrix is displayed below:

![Confusion matrix of RBF SVM on test set](figures/confusion-matrix.png)

The largest confision occured between SIRA and DERMASON, with 55 samples where predicted as DERMASON, while 34 DERMASONS samples were predicted as SIRA. These accounted for 89 out of 182 misclassification, approximately 48.9% of all errors. Confusion also occurred between BARBUNYA and CALI, with 19 BARBUNYA samples predicted as CALI and six samples misclassified in the opposite direction. These patterns are consistent with the overlaps observed in the PCA visualization, although this projection represents only two dimensions.

#### 1.4. Multi-class Classification between One-vs-One (OvO) and One-vs-Rest (OvR)
OvO trains one classifier for each pair of classes, and the predictions are combined through voting, OvR trains one classifier per class against all remaining classes, and the class with the highest decision score is selected. For the Dry Bean dataset, OvO included 21 classifiers, and OvR included 7 of them. In the experimental setup, both OvO and OvR used the same set of 10834 samples for development and 2709 samples for testing. All 16 numerical features were standardized using a scaler fitted only on the training set. As mentioned, RBF achieved the best performance, so both of them used RBF kernel with $C=10$ and gamma = "scale". We used the available library of OvO and OvR (`SVC` and `OneVsRestClassifier`), in which hyperparameters were kept fixed rather than tuned separately for each strategy. The results of OvO and OvR are shown below:

| Strategy | Binary classifiers | Test accuracy (%) | Test error (%) | Macro F1 (%) | Misclassified samples |
| --- | --- | --- | --- | --- | --- |
| OvO | 21 | 93.28 | 6.72 | 94.31 | 182 |
| OvR | 7 | 93.32 | 6.68 | 94.38 | 181 |

As observed, OvR achieved a slightly higher test accuracy than OvO, misclassifying 181 samples, compared with 182 for OvO. The difference was only one test sample, indicating very similar classification performance. The Macro F1 was also slightly higher for OvR, with 94.31% for OvO and 94.38% for OvR. Overall, both strategies achieved comparable predictive performance under the tested configuration.