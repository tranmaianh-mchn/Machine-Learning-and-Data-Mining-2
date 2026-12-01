# ML2 - Labwork 2: Clustering

*26 November - 2 December*

| Name | Student ID |
|---|---|
| Tran Mai Anh | 2410093 |
| Nguyen Van Khanh | 2410460 |

## 1. Clustering with K-means
### 1.1. Dataset 1. Product Classification and Clustering
#### 1.1.1. Dataset Description and Experimental Protocol
- Data source: [Product Classification and Clustering](https://archive.ics.uci.edu/dataset/837/product+classification+and+clustering)
- The dataset contains 35311 records and 7 columns. Here are the feature types:

| Feature | Type |
|---|---|
| Product ID | Identifier |
| Product Title | Unstructured text |
| Merchant ID | Categorical identifier |
| Cluster ID | Reference product-group identifier |
| Cluster Label | Reference group name |
| Category ID | Categorical label |
| Category Label | Categorical label name |

**Data Preprocessing**
- After verifying missing values, duplicate rows, and empty or whitespace-only product titles, it was found that this dataset did not contain any of these issues. Therefore, no records were removed at this stage.

- Input for Clustering is `Product Title`, they were converted to lowercase, stripped of leading and trailing whitespace, and standardized by replacing consecutive whitespace characters with single space. These operations did not modify any product titles

- Since the input consisted of text, the titles were then needed to be transformed into numerical vectors using TF-IDF. With the use of unigrams, which means that each separate token is considered as a feature, the token appeared in at least 2 product titles was retained to help remove titles with no retained tokens. The token can be a character and can contain number or letter.

- After TF-IDF vectorization, 2 records had zero vectors because none of their tokens met the minimum document frequency of two. Therefore, the TF-IDF matrix used for K-means is: $35309$ records $\times 10809$ features

- The K-means was applied only to TF-IDF vectors of Product Title, and Category ID was retained as the categorical label to calculate NMI after clustering. Therefore, Category ID was not used as an input feature.

**Experimental Setup**

- Library: `scikit-learn`. The components used and their purposes are listed below.

| Component | Purpose | 
|---|---|
| `TfidfVectorizer` | Convert product titles into TF-IDF vectors |
| `KMeans` | Perform K-means clustering |
| `normalized_mutual_info_score` | Evaluate agreement between clusters and reference category labels |

- K-means Parameter Settings:

| Parameter | Setting |
|---|---|
| Number of clusters | $k = 2, 3,..., 20$ |
| Initialization | k-means++ |
| Number of initializations | 10 | 
| Maximum iterations | 300 |
| Random seed for initial comparision | 75 |

The experiment ran on the entire processed TF-IDF matrix, with all other parameters held constant, except the number of clusters, $k$ varied from 2 to 20. After that, the inertia, NMI, and number of iterations were recorded for each value of $k$.

#### 1.1.2. Centroid Initialization Strategy
The use of K-means++ is to spread the initial centers distributed far apart, helping to reduce the risk of many centers focusing in the same data area. The basic principle is to select the first centroid randomly, then favor points further from the existing centroids, based on their squared distance to the nearest centroid. This process continues until $k$ initial centroids have been selected.

Since K-means relies on the initial centroid position and can converge to different local optima, with the same parameters and value of $k$, different initializations may produce different cluster assignments, inertia, NMI and number of iterations. Poor initialization may lead to higher final inertia. K-means++ helps improve the starting point but does not guarantee the global optimum. In this dataset, each K-means fit used 10 initializations and retained the result with the lowest inertia.

#### 1.1.3. Experiments with Different Values of $k$
The figure below illustrated the result of $k$:

![Inertia and NMI for different values of $k$ with random seed 75](inertia-nmi.png)

[caption] Figure . Inertia and NMI for different values of $k$ with random seed 75

As shown in the figure, inertia decreased continuously as $k$ increased, but no clear elbow was observed. NMI increased rapidly from $k=2$ to approximately $k=8$, then fluctuated between approximately 0.60 and 0.64. The highest NMI was 0.6442 at $k=16$, while $k=8$ and $k=11$ represented local NMI peaks with fewer clusters. These three values were selected for further evaluation, with $k=10$ included as an additional comparison with the neighboring candidate $k=11$. Since these initial results were obtained using a single random seed, the four candidates were then evaluated across five seeds to assess the stability of their performance.

The selected values of $k$ (8, 10, 11, and 16) were tested on 5 seeds 9, 28, 57, 75, and 367 to assess the stability of the clustering. Then, the mean and standard deviation of inertia and NMI were calculated as shown below.

[caption] Mean and standard deviation of NMI and inertia across 5 random seeds

| $k$ | NMI\_mean | NMI\_std | Inertia\_mean | Inertia\_std |
| --- | --- | --- | --- | --- |
| 8 | 0.617787 | 0.017918 | 32327.930407 | 45.967695 |
| 10 | 0.616325 | 0.033288 | 31948.957492 | 30.933034 |
| 11 | 0.632507 | 0.015098 | 31783.498510 | 52.746598 |
| 16 | 0.633113 | 0.011291 | 31068.191654 | 47.525203 |

Across five random seeds, $k=16$ achieved the highest mean NMI (0.6331) and the lowest NMI standard deviation (0.0113). However, its mean NMI exceeded that of $k=11$ by only 0.0006. Therefore, **$k=11$** was selected as a compromise between category agreement and the number of clusters. This selection was informed by the reference category labels through NMI.

#### 1.1.4. Clustering Quality Evaluation and Discussion
Clustering quality was evaluated using Normalized Mutual Information (NMI), an external validation metric. Geometric normalization was used to compare the predicted clusters with the reference category labels. For the selected $k=11$, the mean NMI was $0.6325 \pm 0.0151$ across five random seeds, reported as mean $\pm$ standard deviation. This was close to the result for $k=16$, which achieved $0.6331 \pm 0.0113$. The table below summarizes the clusters obtained with $k=11$ and random seed 75.

[caption] Cluster characteristics for $k=11$ with random seed 75.

| Cluster | Size | Top tokens | Dominant category | Dominant category (%) |
| --- | --- | --- | --- | --- |
| 0 | 9463 | camera, black, digital, sony, canon, 5, body, ... | Digital Cameras | 28.49 |
| 1 | 2532 | tv, hd, smart, 4k, led, hdr, ultra, inch, sams... | TVs | 100.00 |
| 2 | 1788 | microwave, oven, in, steel, built, stainless, ... | Microwaves | 99.78 |
| 3 | 1957 | free, frost, freezer, fridge, standing, in, wh... | Fridge Freezers | 71.33 |
| 4 | 3555 | intel, processor, 2, core, ghz, xeon, cache, 3... | CPUs | 99.86 |
| 5 | 2531 | washing, machine, white, 1400rpm, spin, 8kg, 9... | Washing Machines | 100.00 |
| 6 | 6050 | fridge, freezer, white, integrated, freestandi... | Fridge Freezers | 47.04 |
| 7 | 2137 | k, ler, geschirrsp, bosch, einbau, siemens, hl... | Dishwashers | 35.14 |
| 8 | 2112 | dishwasher, integrated, place, fully, slimline... | Dishwashers | 99.76 |
| 9 | 2297 | sim, phone, mobile, free, smartphone, iphone, ... | Mobile Phones | 100.00 |
| 10 | 887 | washer, dryer, white, 5kg, 6kg, dry, 7kg, wash... | Washing Machines | 100.00 |

For the selected configuration ($k=11$, seed 75), seven clusters had a dominant-category proportion above 99%. Their top tokens generally reflected identifiable product types. However, clusters 0, 6, and 7 contained mixed categories, with no category accounting for more than half of their records. Washing Machines also dominated two separate clusters, whose top tokens suggested different product descriptions. These results indicate that the clusters captured both category-related vocabulary and distinctions within categories.

## 2. Subspace Clustering and Dimensionality Reduction
### 2.1. Dataset Overview and Preprocessing
- Data source: [Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

The dataset was split into train and test; therefore, we merged the train and test set together to analyze clustering. This dataset consisted of 10299 records and 561 features, with no missing values, duplicate records, or any error value data, so no records were removed at this stage. As observed from the table below, the activity classes were relatively balanced, ranging from 13.65% to 18.88%:

activity\_id | Activity | Count | Percentage (%) |
| --- | --- | --- | --- |
| 1 | WALKING | 1722 | 16.72 |
| 2 | WALKING\_UPSTAIRS | 1544 | 14.99 |
| 3 | WALKING\_DOWNSTAIRS | 1406 | 13.65 |
| 4 | SITTING | 1777 | 17.25 |
| 5 | STANDING | 1906 | 18.51 |
| 6 | LAYING | 1944 | 18.88 |

Before applying PCA and K-means, all features were standardized using z-score normalization. This prevented features with larger variances from dominating the analysis.

### 2.2. PCA and Visualization
PCA was applied to the standardized dataset to reduce its dimensionality. The explained variance of the first 10 PCs are presented in the table below:

[caption] Explained and cumulative variance of the first 10 PCs.

| Principal component (PC) | Explained variance (%) | Cumulative variance (%) |
|---|---|---|
| 1 | 50.74 | 50.74 |
| 2 | 6.24 | 56.98 |
| 3 | 2.69 | 59.67 |
| 4 | 2.45 | 62.12 |
| 5 | 1.89 | 64.01 |
| 6 | 1.63 | 65.64 |
| 7 | 1.41 | 67.06 |
| 8 | 1.22 | 68.27 |
| 9 | 0.99 | 69.26 |
| 10 | 0.95 | 70.21 |

The first two and three principal components retained 56.98% and 59.67% of the total variance, respectively. These representations were used for clustering in 2D and 3D. The 65-component representation, retaining 90.05% of the variance, was also included to examine clustering performance when more information was preserved.

The data were projected onto PC1 and PC2 for 2D visualization by activity:

![Projection by activity](pca.png)

[caption] Projection by activity onto PC1 and PC2.

The projection performed a clear separation mainly along PC1; however, the three walking activities still overlapped, with walking upstairs tend to have lower PC2 values. Sitting, standing, and laying also overlapped considerably. Since the first two components explained only 56.98% of the total variance, the plot provided a partial view of the data structure.

### 2.3. Clustering comparison
K-means was applied to four representations: the original standardized data with 561 features, the first two principal components, the first three principal components, and 65 principal components retaining 90.05% of the total variance. All experiments used six clusters, corresponding to the six reference activity classes, with k-means++ initialization, 10 initializations per fit, and a maximum of 300 iterations. Each configuration was evaluated using five random seeds: 9, 28, 57, 75, and 367. Results are reported as mean $\pm$ standard deviation.

| Space | Dimensions | NMI | ARI | K-means runtime (s) |
| --- | --- | --- | --- | --- |
| Original | 561 | 0.55951 $\pm$ 0.00042 | 0.41929 $\pm$ 0.00016 | 1.01544 $\pm$ 0.14345 |
| PCA 2D | 2 | 0.44247 $\pm$ 0.00006 | 0.27444 $\pm$ 0.00011 | 0.06904 $\pm$ 0.01639 |
| PCA 3D | 3 | 0.44704 $\pm$ 0.00071 | 0.27754 $\pm$ 0.00088 | 0.09074 $\pm$ 0.03382 |
| PCA  90% | 65 | 0.56007 $\pm$ 0.00019 | 0.41981 $\pm$ 0.00021 | 0.15610 $\pm$ 0.01611 |

Clustering quality was evaluated against the reference activity labels using Normalized Mutual Information (NMI) with geometric normalization and Adjusted Rand Index (ARI). NMI measures shared information between the reference labels and cluster assignments, whereas ARI measures pairwise agreement adjusted for chance. ARI was included as an additional evaluation metric beyond those presented in the lecture slides. Higher values indicate better agreement for both metrics.

From the table result, NMI and ARI illustrated a very small decrease, suggest that the clustering quality was largely preserved after dimensionality reduction. Both the original dataset and the PCA representation produced consistent values across 5 random seeds. The average K-means runtime decreased from 1.0135 seconds to 0.1617 seconds, excluding the time required for PCA. Thus, PCA reduced the runtime of K-means while maintaining comparable clustering quality.