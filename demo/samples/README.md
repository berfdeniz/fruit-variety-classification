# Demo sample images

Twenty unmodified images from the official Fruits-360 100×100 `Test/` folder, one per selected class: for every class,
the first test image in [`splits/split.csv`](../../splits/split.csv) order. They were chosen by this fixed rule, not by
looking at model predictions. File names are `<Class_Name>__<original file name>`; for example
`Peach_1__3_100.jpg` is `Test/Peach 1/3_100.jpg`.

These images were never used for training, normalization statistics or model selection. They were part of the single
official test evaluation. Like the whole test set, they show the same physical fruit as the training images of their
class, from other angles, so a correct prediction here is not evidence of generalization to new fruits.

**Source and license.** Fruits-360 dataset, 100×100 version, <https://github.com/fruits-360/fruits-360-100x100>
(commit `bed1c24ee70de1569272de3882fbde88211c08b5`). Copyright (c) 2017-, Mihai Oltean. Licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The images are redistributed unchanged under the same
license.
