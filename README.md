# Facial Attribute Classification

A deep learning project comparing convolutional neural networks and transfer learning architectures for multi-label facial attribute classification using TensorFlow and Keras.

## Objective

Compare custom CNNs, data augmentation and MobileNetV2 transfer learning on a 60,000-image CelebA subset. Each image has six binary dataset labels: Attractive, Heavy_Makeup, Male, Pointy_Nose, Smiling and Young. These annotations are dataset labels, not objective assessments of identity or appearance.

## Method

The notebook uses the supplied Eval split, converts labels from -1/1 to 0/1 and trains three architectures with two metric configurations. The second series uses binary accuracy, which measures individual binary label decisions rather than categorical agreement. A final experiment fine-tunes MobileNetV2.

## Saved validation results

![Validation binary accuracy across four model configurations](docs/assets/validation-accuracy.svg)

| Architecture | Binary accuracy | Loss |
| --- | ---: | ---: |
| CNN | 86.45% | 0.3053 |
| CNN + augmentation | 84.84% | 0.3243 |
| MobileNetV2 frozen | 81.49% | 0.3926 |
| MobileNetV2 fine-tuned | 83.12% | 0.3690 |

These are saved evaluation outputs, not peak epoch values or newly reproduced results. The custom CNN performed best in this experiment. Fine-tuning improved the saved MobileNetV2 result by approximately 1.63 percentage points.

## Reproduce

Open [the notebook](notebooks/facial-attribute-classification.ipynb) in Google Colab with a GPU runtime. Obtain the CelebA subset through authorized access and follow the notebook's dataset setup and training cells. The dataset and model weights are not included. Saved text outputs are retained; embedded rich-media outputs are removed to avoid redistributing face images.

## Limitations

Binary accuracy can conceal class imbalance and subgroup errors. The notebook explores attribute prevalence and makeup-conditioned performance; these observations do not establish causal relationships or general fairness. The final before/after evaluation cells reuse the fine-tuned model, so the comparison above uses the earlier frozen-model evaluation instead. Some original markdown summaries differ from the saved numerical results. No deployment, device latency benchmark or independent test-set performance is claimed.

## Author

Boluwatife Abiona

## Dataset

CelebA — Liu et al. (2015). [Source attribution](docs/attribution.md)
