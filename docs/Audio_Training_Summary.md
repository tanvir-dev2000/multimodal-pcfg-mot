# CSE713 Audio Modality Training & Explainable Artificial Intelligence (XAI) Summary

> **Key Abbreviations:** **CI** = Confidence Interval; **CV** = Cross-Validation; **dBFS** = Decibels Relative to Full Scale; **ESC-50** = Environmental Sound Classification 50-Class Dataset; **kHz** = Kilohertz; **LIME** = Local Interpretable Model-agnostic Explanations; **MFCC** = Mel-Frequency Cepstral Coefficient; **MLP** = Multilayer Perceptron; **PCFG** = Probabilistic Context-Free Grammar; **RBF** = Radial Basis Function; **RMS** = Root Mean Square; **ROC-AUC** = Receiver Operating Characteristic — Area Under the Curve; **SHAP** = SHapley Additive exPlanations; **SVM** = Support Vector Machine; **XGBoost** = Extreme Gradient Boosting.

- **Winning Model:** `RandomForest` (`2,869.6 KB` saved to `models/audio/dhaka_audio_symbolizer.joblib`)
- **Signal Filtering:** 4th-order Butterworth low-pass at `4000 Hz` (95 features) to neutralize the 4.5 kHz narrowband traffic cutoff caught in EDA.
- **Traffic High/Mod Loudness Split Threshold:** `-20.06 dBFS`

## 1. 5-Fold Temporal-Block Cross-Validation (5 Model Families)
| Model              |   Macro_F1_Mean |   Macro_F1_Std |   Macro_F1_CI95_Low |   Macro_F1_CI95_High |   Accuracy_Mean |   ROC_AUC_Mean |   Log_Loss_Mean |   Inf_ms_per_clip |
|:-------------------|----------------:|---------------:|--------------------:|---------------------:|----------------:|---------------:|----------------:|------------------:|
| RandomForest       |          0.9203 |         0.0329 |              0.8794 |               0.9611 |          0.9226 |         0.9823 |          0.3177 |            0.7827 |
| MLP_NeuralNet      |          0.9132 |         0.0388 |              0.865  |               0.9614 |          0.9164 |         0.9702 |          0.3827 |            0.0088 |
| XGBoost            |          0.9109 |         0.0345 |              0.8681 |               0.9538 |          0.9134 |         0.9831 |          0.2837 |            0.0391 |
| SVM_RBF            |          0.8972 |         0.055  |              0.8289 |               0.9656 |          0.8983 |         0.9772 |          0.3255 |            0.0504 |
| LogisticRegression |          0.8785 |         0.0207 |              0.8528 |               0.9042 |          0.8831 |         0.9634 |          0.5042 |            0.0232 |

## 2. Untouched 15% Dhaka Test Performance (n=116)
| Dataset                           | Model        |   Clips |   Accuracy |   Macro_F1 |   Precision |   Recall |   ROC_AUC |   Model_KB |
|:----------------------------------|:-------------|--------:|-----------:|-----------:|------------:|---------:|----------:|-----------:|
| NoisySoundBD Untouched Test (15%) | RandomForest |     116 |     0.8534 |     0.8536 |       0.875 |   0.8633 |    0.9585 |     2869.6 |

### Per-Class Dhaka Test Report
| Class                 |   precision |   recall |   f1-score |    support |
|:----------------------|------------:|---------:|-----------:|-----------:|
| construction_industry |    1        | 0.674419 |   0.805556 |  43        |
| misc                  |    0.76     | 0.974359 |   0.853933 |  39        |
| traffic               |    0.864865 | 0.941176 |   0.901408 |  34        |
| accuracy              |    0.853448 | 0.853448 |   0.853448 |   0.853448 |
| macro avg             |    0.874955 | 0.863318 |   0.853632 | 116        |
| weighted avg          |    0.879702 | 0.853448 |   0.849915 | 116        |

## 3. External Zero-Shot ESC-50 Validation (n=240) & 4 kHz Ablation
| Feature_Mode                  |   Dhaka_Test_MacroF1 |   Dhaka_Test_AUC |   ESC50_Ext_AUC_Raw |   ESC50_Ext_AUC_TrafficVsMisc |   ESC50_Ext_F1 |
|:------------------------------|---------------------:|-----------------:|--------------------:|------------------------------:|---------------:|
| 4 kHz Low-Pass Filtered       |               0.8536 |           0.9585 |              0.7674 |                        0.7308 |         0.5641 |
| Unfiltered Full-Band (11 kHz) |               0.865  |           0.9601 |              0.7719 |                        0.6899 |         0.4941 |

- **ESC-50 Traffic vs Misc AUC (95% Bootstrap CI):** `0.7308` `[0.6698, 0.7892]` | **F1:** `0.5641` `[0.4903, 0.6484]`

## 4. Top-10 Global SHAP Features
| Feature            |   Mean_Abs_SHAP |   SHAP_construction_industry |   SHAP_misc |   SHAP_traffic |
|:-------------------|----------------:|-----------------------------:|------------:|---------------:|
| mfcc_1_p10         |       0.0299304 |                    0.0241992 |  0.0440118  |     0.02158    |
| mfcc_1_p90         |       0.0293177 |                    0.0306403 |  0.0403761  |     0.0169367  |
| mfcc_1_mean        |       0.0279245 |                    0.0240454 |  0.0401403  |     0.0195879  |
| mfcc_10_p90        |       0.0276221 |                    0.0293937 |  0.0127943  |     0.0406782  |
| rms_db_mean        |       0.0269854 |                    0.0211538 |  0.0404365  |     0.0193659  |
| spec_flatness_mean |       0.0231521 |                    0.0341471 |  0.013592   |     0.021717   |
| mfcc_6_p90         |       0.0209252 |                    0.0222458 |  0.00933623 |     0.0311936  |
| mfcc_2_p10         |       0.0198    |                    0.0286119 |  0.0216279  |     0.00916026 |
| mfcc_8_p90         |       0.0185966 |                    0.0117161 |  0.0161974  |     0.0278762  |
| mfcc_3_std         |       0.0174322 |                    0.025835  |  0.00749675 |     0.0189649  |

## 5. Discrete Acoustic Symbol Distribution (Dhaka Test)
| Acoustic_Symbol   |   Count |
|:------------------|--------:|
| A_AMBIENT         |      50 |
| A_CONSTRUCTION    |      29 |
| A_TRAFFIC_HIGH    |      22 |
| A_TRAFFIC_MOD     |      15 |