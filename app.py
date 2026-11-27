
"""
Interfaz WEB de la demostración en tiempo real (Flask + HTML/CSS/JS).

Cámara superior:
    Segmentación panóptica y medición de largo y ancho.

Cámara lateral:
    Detección OpenCV del perfil de madera y estimación del espesor.

Arduino:
    Lectura del peso mediante HX711 por puerto serial.

Registro:
    Cálculo de volumen y densidad.
    Almacenamiento histórico en CSV compatible con Excel.
"""

from __future__ import annotations

import argparse
import json
import re
import serial
import threading
import time

import cv2
import numpy as np

from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    send_from_directory,
    request
)

from utils.config import get_device, load_config, resolve
from utils.measure import Calibration
from utils.pipeline import (
    CameraStream,
    RealtimePipeline,
    black_frame,
    load_predictor,
)
from utils.records import guardar_lamina


class Worker:
    """Lee la cámara superior, ejecuta el modelo y guarda el resultado."""

    def __init__(self, pipe: RealtimePipeline, cam: CameraStream):
        self.pipe = pipe
        self.cam = cam

        self.jpeg = cv2.imencode(
            ".jpg",
            black_frame("Iniciando camara superior...")
        )[1].tobytes()

        self.raw = None
        self.vis = None
        self.lock = threading.Lock()

        threading.Thread(
            target=self.loop,
            daemon=True
        ).start()

    def loop(self):
        while True:
            ok, frame = self.cam.read()

            if not ok or frame is None:
                time.sleep(0.02)
                continue

            try:
                vis, _ = self.pipe.process(frame)

                ok, buf = cv2.imencode(
                    ".jpg",
                    vis,
                    [cv2.IMWRITE_JPEG_QUALITY, 80]
                )

                if not ok:
                    continue

                with self.lock:
                    self.raw = frame.copy()
                    self.vis = vis.copy()
                    self.jpeg = buf.tobytes()

            except Exception as e:
                print(f"Error en cámara superior: {e}")
                time.sleep(0.05)

    def frames(self):
        last = None

        while True:
            with self.lock:
                j = self.jpeg

            if j is not last:
                last = j
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + j + b"\r\n"
                )

            time.sleep(0.01)


class LateralThicknessWorker:
    """Detecta la madera en la cámara lateral y estima su espesor."""

    def __init__(
        self,
        cam: CameraStream,
        pixels_per_cm=45.56,
        threshold=150,
        min_area=1500
    ):
        self.cam = cam
        self.pixels_per_cm = float(pixels_per_cm)
        self.threshold = int(threshold)
        self.min_area = float(min_area)

        self.jpeg = cv2.imencode(
            ".jpg",
            black_frame("Iniciando camara lateral...")
        )[1].tobytes()

        self.espesor_cm = None
        self.espesor_px = None
        self.dimension_mayor_px = None
        self.angulo = None
        self.detectada = False
        self.error = None
        self.frame_size = None

        self.lock = threading.Lock()

        threading.Thread(
            target=self.loop,
            daemon=True
        ).start()

    def process_frame(self, frame):
        alto, ancho = frame.shape[:2]

        x1 = int(ancho * 0.10)
        x2 = int(ancho * 0.90)
        y1 = int(alto * 0.35)
        y2 = int(alto * 0.95)

        roi = frame[y1:y2, x1:x2]
        gris = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        _, mascara = cv2.threshold(
            gris,
            self.threshold,
            255,
            cv2.THRESH_BINARY
        )

        kernel = np.ones((5, 5), np.uint8)

        mascara = cv2.morphologyEx(
            mascara,
            cv2.MORPH_OPEN,
            kernel
        )

        mascara = cv2.morphologyEx(
            mascara,
            cv2.MORPH_CLOSE,
            kernel
        )

        contornos, _ = cv2.findContours(
            mascara,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        result = {
            "espesor_cm": None,
            "espesor_px": None,
            "dimension_mayor_px": None,
            "angulo_lateral": None,
            "espesor_detectado": False,
            "lateral_error": None,
            "lateral_frame_size": [ancho, alto]
        }

        if contornos:
            contorno = max(
                contornos,
                key=cv2.contourArea
            )

            area = cv2.contourArea(contorno)

            if area > self.min_area:
                rect = cv2.minAreaRect(contorno)
                centro, dimensiones, angulo = rect

                dim1, dim2 = dimensiones

                dimension_menor = min(dim1, dim2)
                dimension_mayor = max(dim1, dim2)

                if (
                    dimension_menor > 0
                    and self.pixels_per_cm > 0
                ):
                    espesor_cm = (
                        dimension_menor / self.pixels_per_cm
                    )

                    box = cv2.boxPoints(rect).astype(np.int32)
                    box[:, 0] += x1
                    box[:, 1] += y1

                    cv2.drawContours(
                        frame,
                        [box],
                        0,
                        (0, 255, 0),
                        2
                    )

                    centro_x = int(centro[0] + x1)
                    centro_y = int(centro[1] + y1)

                    cv2.circle(
                        frame,
                        (centro_x, centro_y),
                        5,
                        (0, 0, 255),
                        -1
                    )

                    cv2.putText(
                        frame,
                        f"Espesor estimado: {espesor_cm:.2f} cm",
                        (30, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Dimension menor: {dimension_menor:.1f} px",
                        (30, 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Dimension mayor: {dimension_mayor:.1f} px",
                        (30, 105),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Inclinacion: {angulo:.1f} grados",
                        (30, 140),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 0),
                        2
                    )

                    result.update({
                        "espesor_cm": round(
                            float(espesor_cm), 2
                        ),
                        "espesor_px": round(
                            float(dimension_menor), 1
                        ),
                        "dimension_mayor_px": round(
                            float(dimension_mayor), 1
                        ),
                        "angulo_lateral": round(
                            float(angulo), 1
                        ),
                        "espesor_detectado": True,
                        "lateral_error": None
                    })

        if not result["espesor_detectado"]:
            cv2.putText(
                frame,
                "Madera no detectada",
                (30, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        return frame, result

    def loop(self):
        while True:
            ok, frame = self.cam.read()

            if not ok or frame is None:
                with self.lock:
                    self.detectada = False
                    self.error = (
                        "No se pudo leer la camara lateral"
                    )

                time.sleep(0.02)
                continue

            try:
                vis, result = self.process_frame(frame)

                ok, buf = cv2.imencode(
                    ".jpg",
                    vis,
                    [cv2.IMWRITE_JPEG_QUALITY, 80]
                )

                if not ok:
                    continue

                with self.lock:
                    self.jpeg = buf.tobytes()
                    self.espesor_cm = result["espesor_cm"]
                    self.espesor_px = result["espesor_px"]
                    self.dimension_mayor_px = (
                        result["dimension_mayor_px"]
                    )
                    self.angulo = result["angulo_lateral"]
                    self.detectada = (
                        result["espesor_detectado"]
                    )
                    self.error = result["lateral_error"]
                    self.frame_size = (
                        result["lateral_frame_size"]
                    )

            except Exception as e:
                with self.lock:
                    self.detectada = False
                    self.error = str(e)

                time.sleep(0.05)

    def get_data(self):
        with self.lock:
            return {
                "espesor_cm": self.espesor_cm,
                "espesor_px": self.espesor_px,
                "dimension_mayor_lateral_px": (
                    self.dimension_mayor_px
                ),
                "angulo_lateral": self.angulo,
                "espesor_detectado": self.detectada,
                "lateral_error": self.error,
                "lateral_frame_size": self.frame_size,
                "lateral_pixels_per_cm": self.pixels_per_cm
            }

    def frames(self):
        last = None

        while True:
            with self.lock:
                j = self.jpeg

            if j is not last:
                last = j
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + j + b"\r\n"
                )

            time.sleep(0.01)


class SerialWeightReader:
    """Lee el peso y envía órdenes LED por el mismo puerto serial."""

    def __init__(self, port="COM5", baudrate=115200):
        self.port = port
        self.baudrate = baudrate

        self.weight_g = None
        self.connected = False
        self.error = None

        self.arduino = None
        self.lock = threading.Lock()
        self.write_lock = threading.Lock()

        threading.Thread(
            target=self.loop,
            daemon=True
        ).start()

    def loop(self):
        while True:
            arduino = None

            try:
                print(f"Conectando Arduino en {self.port}...")

                arduino = serial.Serial(
                    self.port,
                    self.baudrate,
                    timeout=1
                )

                with self.write_lock:
                    self.arduino = arduino

                with self.lock:
                    self.connected = True
                    self.error = None

                print("Arduino conectado correctamente.")

                while arduino.is_open:
                    linea = arduino.readline().decode(
                        "utf-8",
                        errors="ignore"
                    ).strip()

                    if not linea:
                        continue

                    coincidencia = re.search(
                        r"Peso de la pieza:\s*(-?\d+(?:\.\d+)?)\s*g",
                        linea
                    )

                    if coincidencia:
                        peso = float(
                            coincidencia.group(1)
                        )

                        with self.lock:
                            self.weight_g = peso

            except Exception as e:
                print(
                    f"Error de comunicacion con Arduino: {e}"
                )

                with self.write_lock:
                    if self.arduino is not None:
                        try:
                            self.arduino.close()
                        except Exception:
                            pass

                    self.arduino = None

                with self.lock:
                    self.connected = False
                    self.error = str(e)

                time.sleep(3)

    def set_led(self, brightness):
        """Envía el brillo LED al Arduino."""

        brightness = int(brightness)

        if brightness < 0 or brightness > 255:
            return False, (
                "El brillo debe estar entre 0 y 255."
            )

        try:
            with self.write_lock:
                if (
                    self.arduino is None
                    or not self.arduino.is_open
                ):
                    return False, "Arduino no está conectado."

                comando = f"LED:{brightness}\n"

                self.arduino.write(
                    comando.encode("utf-8")
                )
                self.arduino.flush()

            return True, (
                f"Orden enviada: LED {brightness}"
            )

        except Exception as e:
            return False, str(e)

    def get_data(self):
        with self.lock:
            return {
                "peso_g": self.weight_g,
                "serial_conectado": self.connected,
                "serial_error": self.error
            }


def load_metrics(cfg):
    """Métricas de test para mostrarlas en la página."""

    names = {
        "mask2former": "Proyecto: Mask2Former panóptico",
        "maskrcnn": "Taller 2: Mask R-CNN re-entrenado",
        "zeroshot": "Taller 2: Mask2Former COCO sin re-entrenar",
    }

    rows = []
    t2 = cfg["taller2_original"]

    rows.append({
        "modelo": "Taller 2 original (dataset cartografía)",
        "IoU": t2["IoU"],
        "mAP": t2["mAP"],
        "F1": t2["F1"],
        "Precision": t2["Precision"],
        "PQ": None,
        "FPS": None,
    })

    for k, n in names.items():
        p = resolve(f"results/metrics_{k}.json")

        if p.exists():
            with open(p, encoding="utf-8") as f:
                m = json.load(f)

            rows.append({
                "modelo": n,
                "IoU": m.get("IoU"),
                "mAP": m.get("mAP"),
                "F1": m.get("F1"),
                "Precision": m.get("Precision"),
                "PQ": m.get("PQ"),
                "FPS": m.get("FPS_inferencia"),
            })

    return {
        "rows": rows,
        "umbrales": cfg["evaluation"]["thresholds"],
    }


def es_numero_positivo(valor):
    """Comprueba que un dato sea numérico, finito y mayor que cero."""

    try:
        numero = float(valor)

        return (
            np.isfinite(numero)
            and numero > 0
        )

    except (TypeError, ValueError):
        return False


def create_app(
    worker: Worker,
    cfg,
    lateral_worker=None,
    weight_reader=None
) -> Flask:

    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static"
    )

    pipe = worker.pipe

    @app.route("/")
    def index():
        return render_template(
            "index.html",
            modelo=getattr(pipe.pred, "name", ""),
            clases=[c for c in cfg["classes"]]
        )

    @app.route("/video_feed")
    def video_feed():
        return Response(
            worker.frames(),
            mimetype="multipart/x-mixed-replace; boundary=frame"
        )

    @app.route("/video_feed_lateral")
    def video_feed_lateral():
        if lateral_worker is None:
            return Response(
                "Camara lateral no disponible",
                status=503
            )

        return Response(
            lateral_worker.frames(),
            mimetype="multipart/x-mixed-replace; boundary=frame"
        )

    @app.route("/api/stats")
    def stats():
        data = dict(pipe.last or {})

        if weight_reader is not None:
            data.update(weight_reader.get_data())
        else:
            data.update({
                "peso_g": None,
                "serial_conectado": False,
                "serial_error": "Lector no iniciado"
            })

        if lateral_worker is not None:
            data.update(lateral_worker.get_data())
        else:
            data.update({
                "espesor_cm": None,
                "espesor_px": None,
                "dimension_mayor_lateral_px": None,
                "angulo_lateral": None,
                "espesor_detectado": False,
                "lateral_error": (
                    "Camara lateral no disponible"
                ),
                "lateral_frame_size": None,
                "lateral_pixels_per_cm": None
            })

        return jsonify(data)

    @app.route("/api/led", methods=["POST"])
    def control_led():
        if weight_reader is None:
            return jsonify(
                ok=False,
                msg="Lector serial no iniciado"
            ), 503

        datos = request.get_json(silent=True) or {}
        brillo = datos.get("brightness")

        if (
            isinstance(brillo, bool)
            or not isinstance(brillo, int)
        ):
            return jsonify(
                ok=False,
                msg="El brillo debe ser un número entero."
            ), 400

        if brillo < 0 or brillo > 255:
            return jsonify(
                ok=False,
                msg="El brillo debe estar entre 0 y 255."
            ), 400

        ok, mensaje = weight_reader.set_led(brillo)

        return jsonify(
            ok=ok,
            msg=mensaje,
            brightness=brillo
        ), (200 if ok else 503)

    # ==========================================================
    # REGISTRO DE LÁMINAS
    # ==========================================================

    @app.route(
        "/api/registrar_lamina",
        methods=["POST"]
    )
    def registrar_lamina():
        """
        Reúne las mediciones de las tres fuentes:
        - Cámara superior: largo y ancho.
        - Arduino: peso.
        - Cámara lateral: espesor.

        Permite guardar registros incompletos.
        La densidad solo se calcula cuando records.py
        recibe masa y las tres dimensiones en centímetros.
        """

        try:
            # --------------------------------------------------
            # 1. Obtener los datos de la cámara superior
            # --------------------------------------------------

            data = dict(pipe.last or {})

            # --------------------------------------------------
            # 2. Incorporar el peso del Arduino
            # --------------------------------------------------

            if weight_reader is not None:
                data.update(weight_reader.get_data())

            # --------------------------------------------------
            # 3. Incorporar el espesor de la cámara lateral
            # --------------------------------------------------

            if lateral_worker is not None:
                data.update(lateral_worker.get_data())

            # --------------------------------------------------
            # 4. Obtener la primera pieza detectada
            # --------------------------------------------------

            piezas = data.get("pieces") or []

            pieza = (
                piezas[0]
                if (
                    piezas
                    and isinstance(piezas[0], dict)
                )
                else {}
            )

            def obtener(*nombres):
                """
                Busca primero en la pieza detectada y después
                en los datos generales del pipeline.
                """

                for nombre in nombres:
                    valor = pieza.get(nombre)

                    if valor is None:
                        valor = data.get(nombre)

                    if valor is not None:
                        return valor

                return None

            # --------------------------------------------------
            # 5. Identificar la unidad de la cámara superior
            # --------------------------------------------------

            unidad = data.get("unit", "px")

            calibrado = (
                unidad == "cm"
                and bool(data.get("calibrado", False))
            )

            # --------------------------------------------------
            # 6. Obtener dimensiones en píxeles
            # --------------------------------------------------

            largo_px = obtener("largo_px")
            ancho_px = obtener("ancho_px")

            if largo_px is None:
                largo_px = obtener("largo")

            if ancho_px is None:
                ancho_px = obtener("ancho")

            # --------------------------------------------------
            # 7. Obtener dimensiones físicas
            # --------------------------------------------------

            largo_cm = obtener("largo_cm")
            ancho_cm = obtener("ancho_cm")

            if calibrado:
                if largo_cm is None:
                    largo_cm = obtener("largo")

                if ancho_cm is None:
                    ancho_cm = obtener("ancho")

            else:
                # Evita interpretar píxeles como centímetros.
                largo_cm = None
                ancho_cm = None

            # --------------------------------------------------
            # 8. Obtener el peso
            # --------------------------------------------------

            peso = data.get("peso_g")

            # --------------------------------------------------
            # 9. Obtener el espesor
            # --------------------------------------------------

            espesor = None

            if data.get("espesor_detectado", False):
                espesor = data.get("espesor_cm")

            # --------------------------------------------------
            # 10. Comprobar si hay alguna medición aprovechable
            # --------------------------------------------------

            mediciones = {
                "peso_g": peso,
                "largo_cm": largo_cm,
                "ancho_cm": ancho_cm,
                "espesor_cm": espesor,
                "largo_px": largo_px,
                "ancho_px": ancho_px
            }

            hay_mediciones = any(
                es_numero_positivo(valor)
                for valor in mediciones.values()
            )

            if not hay_mediciones:
                app.logger.warning(
                    "Intento de registro sin mediciones. "
                    "Datos disponibles: %s",
                    list(data.keys())
                )

                return jsonify(
                    ok=False,
                    msg=(
                        "No hay mediciones disponibles para "
                        "registrar. Verifica que la cámara "
                        "superior detecte la pieza o que el "
                        "Arduino esté enviando el peso."
                    ),
                    datos_disponibles=list(data.keys()),
                    unidad=unidad,
                    calibrado=calibrado
                ), 400

            # --------------------------------------------------
            # 11. Guardar en el CSV
            # --------------------------------------------------

            resultado = guardar_lamina(
                peso_g=peso,
                largo_cm=largo_cm,
                ancho_cm=ancho_cm,
                espesor_cm=espesor,
                largo_px=largo_px,
                ancho_px=ancho_px
            )

            app.logger.info(
                "Registro de lámina guardado: %s",
                resultado
            )

            return jsonify(resultado), 200

        except Exception as e:
            app.logger.exception(
                "Error al registrar la lámina"
            )

            return jsonify(
                ok=False,
                msg=f"No se pudo guardar el registro: {e}"
            ), 500

    # ==========================================================
    # MÉTRICAS Y FIGURAS
    # ==========================================================

    @app.route("/api/metrics")
    def metrics():
        return jsonify(load_metrics(cfg))

    @app.route("/api/figures")
    def figures():
        d = resolve("results/figures")

        want = [
            "perdida_mask2former.png",
            "perdida_maskrcnn.png",
            "comparacion_metricas.png",
            "metricas_val_mask2former.png",
            "dataset_muestras.png",
        ]

        return jsonify([
            f for f in want if (d / f).exists()
        ])

    @app.route("/figures/<path:name>")
    def figure(name):
        return send_from_directory(
            resolve("results/figures"),
            name
        )

    # ==========================================================
    # CALIBRACIÓN
    # ==========================================================

    @app.route("/api/calibrate", methods=["POST"])
    def calibrate():
        with worker.lock:
            frame = (
                None
                if worker.raw is None
                else worker.raw.copy()
            )

        if frame is None:
            return jsonify(
                ok=False,
                msg="Sin imagen de la camara superior"
            )

        ok, msg = pipe.calibrate(frame)

        return jsonify(
            ok=ok,
            msg=msg
        )

    @app.route("/api/reset_calibration", methods=["POST"])
    def reset_cal():
        pipe.calib = Calibration()
        pipe.tracker.tracks.clear()

        return jsonify(
            ok=True,
            msg="Medidas en pixeles"
        )

    # ==========================================================
    # CAPTURA DE IMAGEN
    # ==========================================================

    @app.route("/api/snapshot", methods=["POST"])
    def snapshot():
        with worker.lock:
            vis = (
                None
                if worker.vis is None
                else worker.vis.copy()
            )

        if vis is None:
            return jsonify(
                ok=False,
                msg="Sin imagen"
            )

        p = pipe.save_snapshot(
            vis,
            resolve(cfg["realtime"]["results_dir"])
        )

        return jsonify(
            ok=True,
            msg=f"Guardado {p.name} (+ CSV de medidas)"
        )

    # ==========================================================
    # CONTROLES DE VISUALIZACIÓN
    # ==========================================================

    @app.route(
        "/api/toggle/<what>",
        methods=["POST"]
    )
    def toggle(what):
        if what == "stuff":
            pipe.show_stuff = not pipe.show_stuff

            return jsonify(
                ok=True,
                value=pipe.show_stuff
            )

        if what == "masks":
            pipe.show_masks = not pipe.show_masks

            return jsonify(
                ok=True,
                value=pipe.show_masks
            )

        if what == "aruco":
            pipe.aruco_live = not pipe.aruco_live

            return jsonify(
                ok=True,
                value=pipe.aruco_live
            )

        return jsonify(ok=False), 404

    return app


def camera_source(value):
    """Convierte números de cámara a enteros y conserva las URL."""

    return int(value) if value.isdigit() else value


def main():
    cfg = load_config()
    rc = cfg["realtime"]

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--model",
        default="mask2former",
        choices=[
            "mask2former",
            "maskrcnn",
            "zeroshot"
        ]
    )

    ap.add_argument("--weights")

    ap.add_argument(
        "--camera",
        default=str(rc["camera"]),
        help="URL o índice de la cámara superior"
    )

    ap.add_argument(
        "--camera-lateral",
        default="http://10.12.1.120:8080/video",
        help="URL o índice de la cámara lateral"
    )

    ap.add_argument(
        "--cpu",
        action="store_true"
    )

    ap.add_argument(
        "--port",
        type=int,
        default=5000
    )

    args = ap.parse_args()

    device = get_device(
        "cpu" if args.cpu else cfg["project"]["device"]
    )

    print(
        f"Cargando modelo '{args.model}' en {device}..."
    )

    pred = load_predictor(
        args.model,
        cfg,
        device,
        args.weights
    )

    pipe = RealtimePipeline(
        pred,
        cfg,
        Calibration.load(
            resolve(cfg["measure"]["calibration_file"])
        )
    )

    print("Conectando camara superior...")

    upper_cam = CameraStream(
        camera_source(args.camera),
        rc["width"],
        rc["height"]
    )

    worker = Worker(
        pipe,
        upper_cam
    )

    print(
        "Proceso de cámara superior iniciado."
    )

    lateral_worker = None
    lateral_cam = None

    print("Conectando camara lateral...")

    try:
        lateral_cam = CameraStream(
            camera_source(args.camera_lateral),
            rc["width"],
            rc["height"]
        )

        lateral_worker = LateralThicknessWorker(
            lateral_cam,
            pixels_per_cm=45.56,
            threshold=150,
            min_area=1500
        )

        print(
            "Proceso de cámara lateral iniciado."
        )

    except Exception as e:
        print(
            f"ADVERTENCIA: No se pudo abrir la camara "
            f"lateral: {e}"
        )

        print(
            "La aplicacion continuara con la camara superior."
        )

    weight_reader = SerialWeightReader(
        port="COM5",
        baudrate=115200
    )

    print(
        f"Abra http://127.0.0.1:{args.port} en el navegador"
    )

    app = create_app(
        worker,
        cfg,
        lateral_worker,
        weight_reader
    )

    app.run(
        host="0.0.0.0",
        port=args.port,
        threaded=True,
        debug=False
    )


if __name__ == "__main__":
    main()
