from flask import Flask, render_template, request, send_from_directory
from tensorflow.keras.models import load_model
from keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConvBN(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=True),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=True),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UpsampleBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()

        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),

            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=True),

            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.up(x)


class AttentionGate(nn.Module):
    def __init__(self, f_g, f_x, f_int):
        super().__init__()

        self.W_g = nn.Sequential(
            nn.Conv2d(f_g, f_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(f_int),
        )

        self.W_x = nn.Sequential(
            nn.Conv2d(f_x, f_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(f_int),
        )

        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, kernel_size=1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

    def forward(self, g, x):

        g1 = self.W_g(g)
        x1 = self.W_x(x)

        g1 = F.interpolate(
            g1,
            size=x1.shape[2:],
            mode='bilinear',
            align_corners=True
        )

        psi = self.psi(
            F.relu(g1 + x1, inplace=True)
        )

        return x * psi


class AttentionUNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.pool = nn.MaxPool2d(2)

        self.Conv1 = DoubleConvBN(1, 64)
        self.Conv2 = DoubleConvBN(64, 128)
        self.Conv3 = DoubleConvBN(128, 256)
        self.Conv4 = DoubleConvBN(256, 512)
        self.Conv5 = DoubleConvBN(512, 1024)

        self.Up4 = UpsampleBlock(1024, 512)
        self.Up3 = UpsampleBlock(512, 256)
        self.Up2 = UpsampleBlock(256, 128)
        self.Up1 = UpsampleBlock(128, 64)

        self.Attention4 = AttentionGate(512, 512, 256)
        self.Attention3 = AttentionGate(256, 256, 128)
        self.Attention2 = AttentionGate(128, 128, 64)
        self.Attention1 = AttentionGate(64, 64, 32)

        self.UpConv4 = DoubleConvBN(1024, 512)
        self.UpConv3 = DoubleConvBN(512, 256)
        self.UpConv2 = DoubleConvBN(256, 128)
        self.UpConv1 = DoubleConvBN(128, 64)

        self.Conv = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):

        c1 = self.Conv1(x)

        c2 = self.Conv2(self.pool(c1))

        c3 = self.Conv3(self.pool(c2))

        c4 = self.Conv4(self.pool(c3))

        c5 = self.Conv5(self.pool(c4))

        u4 = self.Up4(c5)

        d4 = self.UpConv4(
            self._pad_cat(
                u4,
                self.Attention4(g=u4, x=c4)
            )
        )

        u3 = self.Up3(d4)

        d3 = self.UpConv3(
            self._pad_cat(
                u3,
                self.Attention3(g=u3, x=c3)
            )
        )

        u2 = self.Up2(d3)

        d2 = self.UpConv2(
            self._pad_cat(
                u2,
                self.Attention2(g=u2, x=c2)
            )
        )

        u1 = self.Up1(d2)

        d1 = self.UpConv1(
            self._pad_cat(
                u1,
                self.Attention1(g=u1, x=c1)
            )
        )

        return torch.sigmoid(self.Conv(d1))

    @staticmethod
    def _pad_cat(up, skip):

        dh = skip.size(2) - up.size(2)
        dw = skip.size(3) - up.size(3)

        if dh > 0 or dw > 0:
            up = F.pad(
                up,
                [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2]
            )

        return torch.cat([skip, up], dim=1)


segmentation_model = AttentionUNet()

state_dict = torch.load(
    'models/segmentation.pth',
    map_location='cpu'
)

segmentation_model.load_state_dict(state_dict)

segmentation_model.eval()

print("Attention U-Net loaded successfully.")

model = load_model('models/model.h5')

app = Flask(__name__)

class_labels = [
    'pituitary',
    'glioma',
    'notumor',
    'meningioma'
]

UPLOAD_FOLDER = './uploads'

SEGMENTED_FOLDER = './segmented'

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

os.makedirs(SEGMENTED_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

app.config['SEGMENTED_FOLDER'] = SEGMENTED_FOLDER

IMAGENET_MEAN = 0.485
IMAGENET_STD = 0.229


def predict_tumor(image_path):

    IMAGE_SIZE = 128

    img = load_img(
        image_path,
        target_size=(IMAGE_SIZE, IMAGE_SIZE)
    )

    img_array = img_to_array(img) / 255.0

    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)

    predicted_class_index = np.argmax(
        predictions,
        axis=1
    )[0]

    confidence_score = np.max(
        predictions,
        axis=1
    )[0]

    if class_labels[predicted_class_index] == 'notumor':
        return "No Tumor", confidence_score

    return (
        f"Tumor: {class_labels[predicted_class_index]}",
        confidence_score
    )


def preprocess_for_segmentation(
    img_bgr,
    input_size=512
):

    img_gray = cv2.cvtColor(
        img_bgr,
        cv2.COLOR_BGR2GRAY
    )

    img_gray = cv2.GaussianBlur(
        img_gray,
        (5, 5),
        0
    )

    img_resized = cv2.resize(
        img_gray,
        (input_size, input_size),
        interpolation=cv2.INTER_LINEAR
    )

    arr = img_resized.astype(np.float32) / 255.0

    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD

    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)


def postprocess_mask(mask_np, h0, w0):

    mask_np = cv2.GaussianBlur(
        mask_np,
        (7, 7),
        0
    )

    print(
        f"[SEG] min={mask_np.min():.4f} "
        f"max={mask_np.max():.4f} "
        f"mean={mask_np.mean():.4f}"
    )

    threshold = max(
        0.35,
        min(0.65, mask_np.mean() + 0.15)
    )

    print(f"[SEG] Threshold = {threshold:.4f}")

    binary = (
        mask_np > threshold
    ).astype(np.uint8) * 255

    binary = cv2.resize(
        binary,
        (w0, h0),
        interpolation=cv2.INTER_NEAREST
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (7, 7)
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel,
        iterations=2
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=3
    )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8
    )

    if num_labels <= 1:
        return np.zeros((h0, w0), dtype=np.uint8)

    areas = stats[1:, cv2.CC_STAT_AREA]

    clean_mask = np.zeros(
        (h0, w0),
        dtype=np.uint8
    )

    for i, area in enumerate(areas):

        if area > 300:
            clean_mask[labels == (i + 1)] = 255

    clean_mask = cv2.GaussianBlur(
        clean_mask,
        (5, 5),
        0
    )

    _, clean_mask = cv2.threshold(
        clean_mask,
        127,
        255,
        cv2.THRESH_BINARY
    )

    return clean_mask


def segment_tumor(image_path, filename):

    img_bgr = cv2.imread(image_path)

    if img_bgr is None:
        print("Failed to load image")
        return None

    h0, w0 = img_bgr.shape[:2]

    img_tensor = preprocess_for_segmentation(
        img_bgr,
        input_size=512
    )

    with torch.no_grad():
        output = segmentation_model(img_tensor)

    mask_np = output[0, 0].cpu().numpy()

    binary_mask = postprocess_mask(
        mask_np,
        h0,
        w0
    )

    overlay = img_bgr.copy()

    if np.sum(binary_mask) > 0:

        prob_resized = cv2.resize(
            mask_np,
            (w0, h0),
            interpolation=cv2.INTER_LINEAR
        )

        prob_resized = cv2.normalize(
            prob_resized,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

        heatmap = cv2.applyColorMap(
            prob_resized,
            cv2.COLORMAP_JET
        )

        alpha = 0.55

        mask_bool = binary_mask > 0

        overlay[mask_bool] = cv2.addWeighted(
            img_bgr,
            1 - alpha,
            heatmap,
            alpha,
            0
        )[mask_bool]

        contours, _ = cv2.findContours(
            binary_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        cv2.drawContours(
            overlay,
            contours,
            -1,
            (0, 255, 255),
            3
        )

    else:

        cv2.putText(
            overlay,
            "No tumor region detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    seg_filename = f"seg_{filename}"

    save_path = os.path.join(
        app.config['SEGMENTED_FOLDER'],
        seg_filename
    )

    cv2.imwrite(
        save_path,
        overlay
    )

    return f'/segmented/{seg_filename}'


@app.route('/', methods=['GET', 'POST'])
def index():

    if request.method == 'POST':

        file = request.files['file']

        if file:

            file_location = os.path.join(
                app.config['UPLOAD_FOLDER'],
                file.filename
            )

            file.save(file_location)

            result, confidence = predict_tumor(
                file_location
            )

            segmented_path = segment_tumor(
                file_location,
                file.filename
            )

            return render_template(
                'index.html',
                result=result,
                confidence=f"{confidence * 100:.2f}%",
                file_path=f'/uploads/{file.filename}',
                segmented_path=segmented_path
            )

    return render_template(
        'index.html',
        result=None
    )


@app.route('/uploads/<filename>')
def get_uploaded_file(filename):

    return send_from_directory(
        app.config['UPLOAD_FOLDER'],
        filename
    )


@app.route('/segmented/<filename>')
def get_segmented_file(filename):

    return send_from_directory(
        app.config['SEGMENTED_FOLDER'],
        filename
    )


if __name__ == '__main__':
    app.run(debug=True)