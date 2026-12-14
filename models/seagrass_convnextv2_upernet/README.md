# Seagrass UPerNet (ConvNeXt V2-Tiny)

This model maps seagrass meadows in shallow, clear water from RGB drone imagery. It outputs WGS84 polygons that mappers review before they are added to OpenStreetMap. It was trained on OpenAerialMap drone orthomosaics of the coast near Hera, Timor-Leste, labelled with OpenStreetMap-style seagrass polygons (`seamark:type=seagrass`). It is a binary model: everything that is not seagrass, such as sand, rock, coral, algae or deep water, is background.

## Architecture

The model has a UPerNet decoder on a ConvNeXt V2-Tiny encoder (timm `convnextv2_tiny.fcmae_ft_in22k_in1k`), with 37.1 M parameters. The pyramid pooling scales are 1, 2, 4 and 8, so the graph exports to ONNX for a fixed 256 × 256 window. The ONNX graph takes RGB windows in [0, 1] and returns one seagrass probability per pixel. ImageNet normalisation and the sigmoid are inside the graph.

The model works at one ground resolution, 1.84 cm per pixel, which is a zoom-23 tile at the latitude of Timor-Leste. A zoom-23 chip is used as it is. A zoom-22 or zoom-21 chip is upscaled to 1.84 cm and cut into 256 px windows, and the window probabilities are stitched back together. Chips at zoom 20 or coarser are refused, because seagrass texture is lost at those resolutions. The live fAIr service serves up to zoom 22, so try-now predictions use zoom-22 tiles upscaled by two.

The postprocess thresholds the probability (0.3 by default). It removes specks and fills small gaps with an opening and a closing, traces the pixel edges, drops polygons under 0.25 m², fills holes under 0.25 m² and simplifies the outlines. Each polygon carries its class (1), a confidence (the mean seagrass probability over the polygon) and its geodesic area in square metres. Polygons are traced per chip, so a meadow that crosses a chip border comes back as two polygons.

## Training data and results

The weights were trained on the zoom-23 build of [hotosm/vhr-seagrass-segmentation](https://huggingface.co/datasets/hotosm/vhr-seagrass-segmentation): 256 px chips from three Tasking Manager drone flights (fAIr projects 55908, 55910 and 55911). The labels of a fourth flight (55909) were left out because large areas were under-mapped. The chips were split spatially in blocks of about 38 m, with a buffer between splits: 2,217 training, 363 validation and 409 test chips. Training started from the ImageNet encoder weights, trained the whole network with a batch of 16 and AdamW, and kept the epoch with the best validation IoU (epoch 18).

The threshold was chosen on validation, where 0.3 gave the best F1 (0.847, IoU 0.734). At that threshold on the test chips, pixel precision is 0.792, recall 0.932, F1 0.856 and IoU 0.748. The test chips come from the same flights as the training chips (other ground, same imagery and dates), so these numbers do not show how the model does on new imagery.

Fine-tuning in fAIr freezes the encoder by default and trains only the decoder. This keeps what the encoder has learnt when a new site has few labels. Set `freeze_encoder` to false, or set `unfreeze_from`, to train ConvNeXt stages too. The training split holds out whole blocks of OAM tiles (`block_size`, 4 by default), so a dataset needs chips in at least two blocks. Validation reports seagrass pixel IoU, F1, precision and recall at the confidence threshold.

## Labels

OpenStreetMap has few seagrass polygons, and none in Timor-Leste at the time of writing. A fine-tuning dataset therefore usually comes with its own labels: polygons whose `class` property is `seagrass`, or that carry `seamark:type=seagrass`. Label every meadow inside the chips, because unlabelled seagrass counts as background. The committed sample covers 25 zoom-23 chips near Hera that are fully inside the training labels.

## Limitations

The model has seen one coast, one season and one drone survey campaign. Expect lower accuracy on other imagery, in turbid or deep water, under sun glint and waves, and where dense algae or dark rock look like seagrass. Precision is lower than recall: the model tends to call uniform dark bottom seagrass. Raise the confidence threshold if a site returns too many false meadows. Satellite imagery is far too coarse for this model. Mappers should review every polygon before adding it to OpenStreetMap.

## Usage

Follow the [fAIr contribution guide](https://hotosm.github.io/fAIr-models/contributing/model/) for the commands to build, fine-tune, serve and try the model. The inference parameters are `confidence_threshold`, `min_area_m2` and `simplify_m`.

## Licensing

The weights are released under CC-BY-NC-4.0, because the ConvNeXt V2 ImageNet weights they start from are CC-BY-NC-4.0. The code in this folder is part of fAIr-models and uses AGPL-3.0-only. The training imagery is CC BY 4.0 (OpenAerialMap) and the labels are ODbL-1.0.

Inference uses ONNX Runtime (MIT), NumPy, Pillow, pyproj and Rasterio (BSD-style licences). Training adds PyTorch (BSD-3-Clause), timm (Apache-2.0) and ONNX (Apache-2.0).

## Citation

Sanghyun Woo, Shoubhik Debnath, Ronghang Hu, Xinlei Chen, Zhuang Liu, In So Kweon and Saining Xie. [ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders](https://arxiv.org/abs/2301.00808), CVPR 2023.

Tete Xiao, Yingcheng Liu, Bolei Zhou, Yuning Jiang and Jian Sun. [Unified Perceptual Parsing for Scene Understanding](https://arxiv.org/abs/1807.10221), ECCV 2018.
