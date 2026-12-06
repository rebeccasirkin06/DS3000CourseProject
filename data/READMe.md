# Dataset Instructions

## Dataset Source

- Dataset: Miami House Sale Prices
- Source: OpenML
- Dataset ID: 43093
- URL: https://www.openml.org/d/43093
- Number of observations: 13,932
- Target variable: `SALE_PRC`

## Data Download and Placement

Download the dataset in ARFF format from the OpenML dataset page if it is not already available locally.

Save the file as `miami2016.arff` in the root directory of the repository, alongside `DS3000_Project_Group02-checkpoint_WORKING.ipynb`.

The notebook loads the dataset using a relative path.

## Data Processing

All data auditing, preprocessing, feature selection, and training, validation, and test splitting are performed within the project notebook.

The parcel identifier (`PARCELNO`) is used for group-based splitting to prevent repeated property records from appearing across different dataset splits. It is excluded from the predictive features.

Refer to the original OpenML dataset page for source attribution and applicable licensing information.