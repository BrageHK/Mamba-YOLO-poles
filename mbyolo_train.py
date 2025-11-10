from ultralytics import YOLO
import argparse
import os
from datetime import datetime

from codecarbon import EmissionsTracker


ROOT = os.path.abspath('.') + "/"


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default=ROOT + '/ultralytics/cfg/datasets/coco.yaml', help='dataset.yaml path')
    parser.add_argument('--config', type=str, default=ROOT + '/ultralytics/cfg/models/mamba-yolo/Mamba-YOLO-T.yaml', help='model path(s)')
    parser.add_argument('--batch_size', type=int, default=512, help='batch size')
    parser.add_argument('--imgsz', '--img', '--img-size', type=int, default=640, help='inference size (pixels)')
    parser.add_argument('--task', default='train', help='train, val, test, speed or study')
    parser.add_argument('--device', default='0,1,2,3,4,5,6,7', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--workers', type=int, default=128, help='max dataloader workers (per RANK in DDP mode)')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--optimizer', default='SGD', help='SGD, Adam, AdamW')
    parser.add_argument('--amp', action='store_true', help='open amp')
    parser.add_argument('--project', default=ROOT + '/output_dir/mscoco', help='save to project/name')
    parser.add_argument('--name', default='mambayolo', help='save to project/name')
    parser.add_argument('--half', action='store_true', help='use FP16 half-precision inference')
    parser.add_argument('--dnn', action='store_true', help='use OpenCV DNN for ONNX inference')
    opt = parser.parse_args()
    return opt


if __name__ == '__main__':
    opt = parse_opt()
    task = opt.task
    args = {
        "data": ROOT + opt.data,
        "epochs": opt.epochs,
        "workers": opt.workers,
        "batch": opt.batch_size,
        "optimizer": opt.optimizer,
        "device": opt.device,
        "amp": opt.amp,
        "project": ROOT + opt.project,
        "name": opt.name,
        "single_cls": True,
        "patience": 100,
        "cache": True,
        "lr0": 0.005,
        "imgsz": 720
    }
    model_conf = ROOT + opt.config

    # Create unique emissions tracking configuration
    # Use SLURM job ID and array task ID if available, otherwise use timestamp
    job_id = os.environ.get('SLURM_JOB_ID', 'local')
    array_task_id = os.environ.get('SLURM_ARRAY_TASK_ID', '0')
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Create a unique project name based on dataset
    dataset_name = os.path.basename(os.path.dirname(opt.data))
    project_name = f"mamba-yolo_{dataset_name}_job{job_id}_task{array_task_id}"

    # Set emissions output directory to match the training output directory
    emissions_dir = os.path.join(ROOT, opt.project, "emissions")
    os.makedirs(emissions_dir, exist_ok=True)

    # Initialize tracker with unique configuration
    tracker = EmissionsTracker(
        project_name=project_name,
        output_dir=emissions_dir,
        output_file=f"emissions_job{job_id}_task{array_task_id}_{timestamp}.csv"
    )
    tracker.start()
    try:
        task_type = {
            "train": YOLO(model_conf).train(**args),
            "val": YOLO(model_conf).val(**args),
            #"test": YOLO(model_conf).test(**args),
        }
        task_type.get(task)
    finally:
        tracker.stop()
