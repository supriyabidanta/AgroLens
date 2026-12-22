# AgroLens: leaf disease and irrigation water prototype

A capstone project for Google's Generative AI course on Kaggle. It takes a leaf photo and a district in Telangana, India, and writes a short PDF report.

1. **Classify the leaf.** ResNet18, fine-tuned on PlantVillage.
2. **Look up the water.** Average groundwater chemistry for the district from 2018 to 2020, with simple threshold flags.
3. **Search a handbook.** TF-IDF finds the sections of a plant disease handbook that match the predicted disease.
4. **Write the explanation.** Gemini gets the prediction, the water data and the handbook sections. A LangChain agent can also call the classifier and the handbook search as tools.
5. **Save a PDF report.**

## Status

This is a prototype and should not be used for farming decisions.

- **The first version did not really classify leaves.** `classify_leaf` returned the name of the image's folder and a random confidence value. It also sent the first ten handbook chunks to Gemini for every question. Both are now fixed in the code.
- **The fixed version has not been run end to end.** It needs a trained classifier, the Kaggle datasets and a Gemini API key. There is no accuracy to report until `train_classifier.py` has been run.
- **The sample report** (`plant_report_VIKARABAD_...pdf`) came from the first version. Its diagnosis is the known label, not a prediction.

## Limitations

- PlantVillage photos are single leaves on plain backgrounds. Accuracy on them says little about photos taken in a field.
- PlantVillage has several photos of some leaves, and the split is by photo. The same leaf can be in the training and test sets, so the test accuracy will be too high.
- PlantVillage has no locations, so the demo gives each image a random district. The link between a leaf and its water data is not real.
- The handbook is a 1943 Montana bulletin. Some of its treatments, such as mercury fungicides, are no longer acceptable. It also covers only a few of the PlantVillage diseases. Replace it before any real use.
- The water thresholds and fertilizer tips are simple rules that have not been checked by an agronomist.

## Run it

```bash
pip install -r requirements.txt
python train_classifier.py --data path/to/PlantVillage --out leaf_classifier.pt
```

The script splits the images 70/15/15 into training, validation and test sets, and prints the test results per class.

Then, on Kaggle:

1. Upload `leaf_classifier.pt` as a dataset named `leaf-classifier`.
2. Add the PlantVillage and groundwater datasets below, and the handbook PDF as `disease-info`.
3. Save your Gemini key as a Kaggle secret named `Gemini-API`.
4. Run `leaf-disease-assistant.ipynb`. If `gemini-1.5-pro` is no longer available, change the model name in the two cells that use it.

## Data

- [PlantVillage](https://www.kaggle.com/datasets/arjuntejaswi/plant-village)
- [Telangana post-monsoon groundwater quality](https://www.kaggle.com/datasets/sivapriyagarladinne/telangana-post-monsoon-ground-water-quality-data)
- Morris and Afanasiev, *Handbook of Plant Diseases and Their Control for Montana*, Montana Extension Service Bulletin 216, 1943

## Author

Supriya Bidanta, Indiana University Bloomington
