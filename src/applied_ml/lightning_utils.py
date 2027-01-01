import sys
from tqdm import tqdm
from lightning.pytorch.callbacks import TQDMProgressBar


class TextTQDMProgressBar(TQDMProgressBar):

    def init_train_tqdm(self):
        return tqdm(
            desc=self.train_description,
            position=(2 * self.process_position),
            disable=self.is_disabled,
            leave=True,
            dynamic_ncols=False,
            ncols=100,
            file=sys.stdout,
            smoothing=0,
        )

    def init_validation_tqdm(self):
        # Disable separate validation bar so it doesn't clutter GitHub output
        return tqdm(disable=True)

    def init_test_tqdm(self):
        return tqdm(
            desc='Testing',
            position=(2 * self.process_position),
            disable=self.is_disabled,
            leave=True,
            dynamic_ncols=False,
            ncols=100,
            file=sys.stdout,
        )
