"""Pruebas de identidad entre recortes, curación y conteo sin anotaciones inventadas."""

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon, box

from common.yolo.counting import (
    Deteccion, exportar_instancias, fusionar, geometria_mascara,
    mascara_local, predecir_instancias, ventanas,
)
from common.yolo.device import seleccionar_dispositivo
from common.yolo.review import compilar_revision, restaurar_revision, verificar_revision
from common.yolo.annotations import etiquetas_anotacion, leer_instancias, rasterizar_instancia
from common.yolo.evaluation import evaluar


class RecortesTest(unittest.TestCase):
    def test_cobertura_incluye_bordes_y_imagenes_pequenas(self):
        for ancho,alto in [(10,12),(512,512),(519,1030)]:
            cobertura=np.zeros((alto,ancho),dtype=bool)
            regiones=ventanas(ancho,alto)
            self.assertEqual(len(regiones),len(set(regiones)))
            for x1,y1,x2,y2 in regiones:
                cobertura[y1:y2,x1:x2]=True
                self.assertLessEqual(x2-x1,512)
                self.assertLessEqual(y2-y1,512)
            self.assertTrue(cobertura.all())

    def test_no_solapamiento_invalido(self):
        with self.assertRaises(ValueError):
            ventanas(512,512,solapamiento=1)

    def test_mascara_con_hueco_y_componentes_no_crea_puentes(self):
        mascara=np.zeros((40,60),dtype=np.uint8)
        mascara[2:20,2:20]=1
        mascara[7:12,7:12]=0
        mascara[25:38,40:58]=1
        g=geometria_mascara(mascara,100,200)
        self.assertEqual(g.geom_type,"MultiPolygon")
        restaurada,bounds=mascara_local(g,200,300)
        x,y,_,_=bounds
        self.assertEqual(restaurada[208-y,108-x],0)
        self.assertEqual(restaurada[230-y,130-x],0)
        self.assertEqual(restaurada[230-y,145-x],1)

    def test_objeto_largo_se_cuenta_una_vez(self):
        entradas=[Deteccion(box(0,20,512,60),.8,0,0),
                  Deteccion(box(256,20,768,60),.9,0,1),
                  Deteccion(box(512,20,1024,60),.7,0,2)]
        salida=fusionar(entradas)
        self.assertEqual(len(salida),1)
        self.assertEqual(salida[0]["geometria"].bounds,(0,20,1024,60))

    def test_cajas_que_se_cruzan_no_fusionan_mascaras_distintas(self):
        a=Polygon([(0,0),(100,100),(95,100),(0,5)])
        b=Polygon([(100,0),(0,100),(0,95),(95,0)])
        self.assertEqual(len(fusionar([Deteccion(a,.9,0,0),Deteccion(b,.9,0,1)])),2)

    def test_no_colapsa_instancias_del_mismo_recorte_por_transitividad(self):
        entradas=[Deteccion(box(0,0,20,20),.9,0,0),
                  Deteccion(box(21,0,41,20),.9,0,0),
                  Deteccion(box(0,0,41,20),.8,0,1)]
        self.assertEqual(len(fusionar(entradas)),2)

    def test_no_fusiona_clases_diferentes(self):
        self.assertEqual(len(fusionar([Deteccion(box(0,0,10,10),.9,0,0),
                                      Deteccion(box(0,0,10,10),.9,1,1)])),2)

    def test_exporta_cero_y_preserva_mascaras_superpuestas(self):
        with tempfile.TemporaryDirectory() as temp:
            raiz=Path(temp)
            imagen=np.zeros((64,64,3),dtype=np.uint8)
            exportar_instancias([],imagen,raiz/"vacio")
            self.assertEqual(json.loads((raiz/"vacio/instancias.json").read_text()),[])
            self.assertEqual(cv2.imread(str(raiz/"vacio/ids.png"),cv2.IMREAD_UNCHANGED).max(),0)
            instancias=[{"id":1,"geometria":box(1,1,20,20),"confianza":.9,"clase":0,"recortes":[0],"toca_borde":True},
                        {"id":2,"geometria":box(10,10,30,30),"confianza":.8,"clase":0,"recortes":[0],"toca_borde":False}]
            exportar_instancias(instancias,imagen,raiz/"dos")
            with np.load(raiz/"dos/mascaras.npz",allow_pickle=False) as datos:
                self.assertEqual(len(datos.files),3)
                self.assertEqual(datos["bbox"].shape,(2,4))
            mapa=cv2.imread(str(raiz/"dos/ids.png"),cv2.IMREAD_UNCHANGED)
            self.assertEqual(mapa[15,15],1)
            self.assertEqual(mapa[25,25],2)

    def test_inferencia_vacia_por_lotes_no_inventa_instancias(self):
        from types import SimpleNamespace
        class Modelo:
            def __init__(self): self.lotes=[]
            def predict(self,fotos,**kwargs):
                self.lotes.append(len(fotos))
                return [SimpleNamespace(boxes=[],masks=None) for _ in fotos]
        modelo=Modelo()
        instancias,stats=predecir_instancias(modelo,np.zeros((600,900,3),dtype=np.uint8),device="cpu",batch=2)
        self.assertEqual(instancias,[])
        self.assertLessEqual(max(modelo.lotes),2)
        self.assertEqual(sum(modelo.lotes),stats["recortes"])

    def test_inferencia_desplaza_y_fusiona_un_objeto_visto_en_dos_recortes(self):
        import torch
        from ultralytics.engine.results import Results
        class Modelo:
            def predict(self,fotos,**kwargs):
                self_test.assertTrue(kwargs["retina_masks"])
                self_test.assertFalse(kwargs["tile"])
                resultados=[]
                for foto,x in zip(fotos,[300,44]):
                    mask=np.zeros(foto.shape[:2],dtype=np.uint8)
                    mask[200:261,x:x+151]=1
                    resultados.append(Results(foto,path="a.png",names={0:"miotubo"},
                        boxes=torch.tensor([[x,200,x+151,261,.9,0]]),
                        masks=torch.from_numpy(mask[None])))
                return resultados
        self_test=self
        salida,stats=predecir_instancias(Modelo(),np.zeros((512,768,3),dtype=np.uint8),device="cpu",batch=2)
        self.assertEqual(stats["detecciones_brutas"],2)
        self.assertEqual(len(salida),1)
        self.assertEqual(salida[0]["geometria"].bounds,(300,200,450,260))
        self.assertFalse(salida[0]["toca_borde"])

    def test_tejido_se_predice_siempre_y_no_se_descarta_por_grande(self):
        import torch
        from ultralytics.engine.results import Results
        nombres={0:"miotubo",1:"tejido"}
        class Modelo:
            names=nombres
            def predict(self,fotos,**kwargs):
                self_test.assertEqual(kwargs["classes"],[0,1])
                self_test.assertEqual(kwargs["imgsz"],256)
                foto=fotos[0]
                capa=np.zeros(foto.shape[:2],dtype=np.uint8); capa[0:400,0:400]=1
                tubo=np.zeros_like(capa); tubo[450:470,100:300]=1
                enorme=np.zeros_like(capa); enorme[:,:]=1
                return [Results(foto,path="a.png",names=nombres,
                    boxes=torch.tensor([[0,0,400,400,.9,1],[100,450,300,470,.8,0],[0,0,512,512,.7,0]]),
                    masks=torch.from_numpy(np.stack([capa,tubo,enorme])))]
        self_test=self
        imagen=np.zeros((512,512,3),dtype=np.uint8)
        salida,stats=predecir_instancias(Modelo(),imagen,device="cpu",imgsz=256)
        # La capa cubre más de area_maxima y se conserva; el miotubo enorme no.
        self.assertEqual([i["clase"] for i in salida],[0,1])
        self.assertEqual(stats["mascaras_descartadas"],1)
        with tempfile.TemporaryDirectory() as temp:
            registros=exportar_instancias(salida,imagen,Path(temp)/"salida")
        self.assertEqual([r["clase"] for r in registros],[1,0])


class ConteosTest(unittest.TestCase):
    def test_no_evalua_sin_revision_manual(self):
        with self.assertRaises(ValueError):
            evaluar({"a":{"conteo":"3","en_borde":"1"}}, {"a":{"revisado":"no"}})

    def test_error_y_cero_manual(self):
        pred={"a":{"conteo":"3","en_borde":"1"},"b":{"conteo":"2","en_borde":"0"}}
        real={"a":{"revisado":"si","conteo_manual":"5","borde_manual":"2"},
              "b":{"revisado":"si","conteo_manual":"0","borde_manual":"0"}}
        salida=evaluar(pred,real)
        self.assertEqual(salida["mae"],2)
        self.assertEqual(salida["sesgo"],0)
        self.assertEqual(salida["mae_borde"],.5)

    def test_conteos_invalidos_no_se_ignoran(self):
        pred={"a":{"conteo":"3","en_borde":"1"}}
        for valor in ["", "-1", "2.5"]:
            with self.assertRaises(ValueError):
                evaluar(pred,{"a":{"revisado":"si","conteo_manual":valor,"borde_manual":"0"}})


class DispositivoTest(unittest.TestCase):
    @patch("torch.cuda.device_count",return_value=1)
    @patch("torch.cuda.is_available",return_value=True)
    def test_cuda_prioritaria_y_alias(self,*_):
        self.assertEqual(seleccionar_dispositivo(),"0")
        self.assertEqual(seleccionar_dispositivo("cuda:0"),"0")
        with self.assertRaises(ValueError): seleccionar_dispositivo("1")

    @patch("torch.cuda.is_available",return_value=False)
    def test_no_cae_a_cpu_si_se_solicita_nvidia(self,*_):
        with self.assertRaises(ValueError): seleccionar_dispositivo("0")


class RevisionTest(unittest.TestCase):
    def crear_lote(self,raiz):
        (raiz/"images").mkdir()
        (raiz/"labels").mkdir()
        filas=[]
        for i,split in enumerate(["train","val","test"]):
            nombre=f"{i}.png"
            Image.new("RGB",(64,64),(i*70,0,0)).save(raiz/"images"/nombre)
            datos={"imageWidth":64,"imageHeight":64,"shapes":[
                {"label":"miotubo","shape_type":"polygon","group_id":None,
                 "points":[[0,0],[20,0],[20,20],[0,20]]}]}
            (raiz/"labels"/f"{i}.json").write_text(json.dumps(datos))
            filas.append({"imagen":nombre,"split":split,"grupo_biologico":str(i),"anotaciones_completas":"si"})
        return filas

    def guardar(self,raiz,filas):
        with (raiz/"revision.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(filas[0]));w.writeheader();w.writerows(filas)

    def test_restaura_anotaciones_compartidas_y_preserva_destino_existente(self):
        with tempfile.TemporaryDirectory() as temp:
            raiz=Path(temp);origen=raiz/"origen";origen.mkdir()
            filas=self.crear_lote(origen);self.guardar(origen,filas)
            (origen/"particion.json").write_text('{}')
            archivos=[]
            for fila in filas:
                n=fila['imagen']
                archivos.append({'nombre':n,'sha256_imagen':hashlib.sha256((origen/'images'/n).read_bytes()).hexdigest(),
                    'sha256_anotacion':hashlib.sha256((origen/'labels'/f'{Path(n).stem}.json').read_bytes()).hexdigest()})
            (origen/'manifest.json').write_text(json.dumps({'imagenes':archivos,
                'sha256_revision_csv':hashlib.sha256((origen/'revision.csv').read_bytes()).hexdigest()}))
            salida=restaurar_revision(origen,origen/'images',raiz/'restaurado')
            self.assertEqual(verificar_revision(salida)['instancias'],3)
            self.assertEqual((salida/'revision.csv').read_bytes(),(origen/'revision.csv').read_bytes())
            with self.assertRaisesRegex(ValueError,'Ya existe'):
                restaurar_revision(origen,origen/'images',salida)
            Image.new('RGB',(64,64),(123,123,123)).save(origen/'images/0.png')
            with self.assertRaisesRegex(ValueError,'no coincide'):
                restaurar_revision(origen,origen/'images',raiz/'incorrecto')
            self.assertFalse((raiz/'incorrecto').exists())

    def test_exporta_portable_sin_rutas_locales(self):
        with tempfile.TemporaryDirectory() as temp:
            raiz=Path(temp);filas=self.crear_lote(raiz);self.guardar(raiz,filas)
            yaml=compilar_revision(raiz)
            self.assertNotIn(str(raiz),yaml.read_text())
            self.assertTrue((yaml.parent/"images/test/2.png").exists())
            self.assertTrue(json.loads((yaml.parent/"protocolo.json").read_text())["anotaciones_completas"])

    def test_json_guardado_junto_a_imagen_y_hueco_no_crea_instancia(self):
        from ultralytics.data.dataset import YOLODataset
        from ultralytics.cfg import get_cfg
        with tempfile.TemporaryDirectory() as temp:
            raiz=Path(temp);filas=self.crear_lote(raiz);self.guardar(raiz,filas)
            datos=json.loads((raiz/"labels/0.json").read_text())
            datos["shapes"] += [
                {"label":"hueco","shape_type":"polygon","group_id":None,
                 "points":[[5,5],[15,5],[15,15],[5,15]]},
                {"label":"miotubo","shape_type":"polygon","group_id":None,
                 "points":[[30,30],[60,30],[60,60],[30,60]]}]
            (raiz/"images/0.json").write_text(json.dumps(datos))
            yaml=compilar_revision(raiz)
            lineas=(yaml.parent/"labels/train/0.txt").read_text().splitlines()
            self.assertEqual(len(lineas),2)
            self.assertTrue(all(l.startswith("0 ") for l in lineas))
            protocolo=json.loads((yaml.parent/"protocolo.json").read_text())
            self.assertEqual(protocolo["imagenes"][0]["anotacion"],"images/0.json")
            self.assertEqual(protocolo["imagenes"][0]["huecos"],1)
            # Cargador real: remuestreo de segmentos, normalización y máscaras.
            for ratio in (1,4):
                ds=YOLODataset(img_path=str(yaml.parent/"images/train"),imgsz=64,
                    augment=False,cache=False,task="segment",
                    hyp=get_cfg(overrides={"mask_ratio":ratio,"overlap_mask":False}),
                    data={"names":{0:"miotubo"},"nc":1,"channels":3})
                muestra=ds[0]
                self.assertEqual(len(muestra["cls"]),2)
                mascaras=muestra["masks"].numpy()
                self.assertEqual(mascaras[0,10//ratio,10//ratio],0)
                self.assertEqual(mascaras[0,2//ratio,2//ratio],1)
                self.assertEqual(mascaras[1,44//ratio,44//ratio],1)

    def test_varios_huecos_en_red_ramificada_siguen_siendo_una_instancia(self):
        from ultralytics.utils.ops import resample_segments
        from ultralytics.data.utils import polygon2mask
        with tempfile.TemporaryDirectory() as temp:
            ruta=Path(temp)/"red.json"
            formas=[{"label":"miotubo","shape_type":"polygon","points":
                [[0,0],[63,0],[63,30],[40,30],[40,63],[0,63]]}]
            for x in (8,22):
                formas.append({"label":"hueco","shape_type":"polygon","points":
                    [[x,8],[x+8,8],[x+8,20],[x,20]]})
            ruta.write_text(json.dumps({"imageWidth":64,"imageHeight":64,"shapes":formas}))
            lineas,stats=etiquetas_anotacion(ruta,64,64)
            self.assertEqual(stats,{"instancias":1,"huecos":2})
            segmento=np.array([float(v) for v in lineas[0].split()[1:]],dtype=np.float32).reshape(-1,2)*64
            segmento=resample_segments([segmento])[0]
            mascara=polygon2mask((64,64),[segmento.reshape(-1)])
            self.assertEqual(mascara[12,12],0)
            self.assertEqual(mascara[12,26],0)
            self.assertEqual(mascara[50,20],1)
            # Los huecos siguen vacíos después de trasladar y recortar el polígono.
            recortado=(segmento-[5,5]).clip(0,39)
            mascara=polygon2mask((40,40),[recortado.reshape(-1)])
            self.assertEqual(mascara[7,7],0)
            self.assertEqual(mascara[7,21],0)

    def test_rechaza_huecos_sin_padre_ambiguos_y_que_borran_instancia(self):
        with tempfile.TemporaryDirectory() as temp:
            ruta=Path(temp)/"a.json"
            exterior={"label":"miotubo","shape_type":"polygon","points":[[0,0],[40,0],[40,40],[0,40]]}
            interior={"label":"hueco","shape_type":"polygon","points":[[5,5],[15,5],[15,15],[5,15]]}
            for formas in ([interior],[exterior,exterior,interior]):
                ruta.write_text(json.dumps({"imageWidth":64,"imageHeight":64,"shapes":formas}))
                with self.assertRaisesRegex(ValueError,"exactamente un miotubo"):
                    leer_instancias(ruta,64,64)
            igual=dict(exterior,label="hueco")
            ruta.write_text(json.dumps({"imageWidth":64,"imageHeight":64,"shapes":[exterior,igual]}))
            with self.assertRaisesRegex(ValueError,"vacía"):
                etiquetas_anotacion(ruta,64,64)

    def test_rechaza_revision_pendiente_y_fuga_de_grupos(self):
        with tempfile.TemporaryDirectory() as temp:
            raiz=Path(temp);filas=self.crear_lote(raiz)
            for fila in filas: fila["anotaciones_completas"]="no"
            self.guardar(raiz,filas)
            with self.assertRaises(ValueError): compilar_revision(raiz)
            for fila in filas:
                fila["anotaciones_completas"]="si";fila["grupo_biologico"]="mismo"
            self.guardar(raiz,filas)
            with self.assertRaises(ValueError): compilar_revision(raiz)

    def test_rechaza_imagen_duplicada_entre_particiones(self):
        with tempfile.TemporaryDirectory() as temp:
            raiz=Path(temp);filas=self.crear_lote(raiz)
            (raiz/"images/1.png").write_bytes((raiz/"images/0.png").read_bytes())
            self.guardar(raiz,filas)
            with self.assertRaises(ValueError): compilar_revision(raiz)

    def test_particion_provisional_requiere_opcion_y_no_inventa_grupos(self):
        with tempfile.TemporaryDirectory() as temp:
            raiz=Path(temp);filas=self.crear_lote(raiz)
            for fila in filas: fila["grupo_biologico"]=""
            self.guardar(raiz,filas)
            with self.assertRaisesRegex(ValueError,"grupo biológico"):
                compilar_revision(raiz)
            yaml=compilar_revision(raiz,particion_por_imagen=True)
            protocolo=json.loads((yaml.parent/"protocolo.json").read_text())
            self.assertFalse(protocolo["particion_por_grupo_biologico"])
            self.assertEqual(protocolo["independencia_biologica"],"no_verificada")
            self.assertTrue(all(not fila["grupo_biologico"] for fila in protocolo["imagenes"]))
            self.assertEqual((yaml.parent/"test.txt").read_text(),"2.png\n")

    def test_opcion_provisional_tampoco_permite_fuga_de_grupos_conocidos(self):
        with tempfile.TemporaryDirectory() as temp:
            raiz=Path(temp);filas=self.crear_lote(raiz)
            for fila in filas: fila["grupo_biologico"]="mismo"
            self.guardar(raiz,filas)
            with self.assertRaisesRegex(ValueError,"particiones distintas"):
                compilar_revision(raiz,particion_por_imagen=True)
            for fila in filas: fila["grupo_biologico"]=""
            self.guardar(raiz,filas)
            (raiz/"images/1.png").write_bytes((raiz/"images/0.png").read_bytes())
            with self.assertRaisesRegex(ValueError,"duplicada"):
                compilar_revision(raiz,particion_por_imagen=True)


class EntrenamientoTest(unittest.TestCase):
    def test_cuda_lotes_cache_y_recortes_llegan_a_train_y_val(self):
        from types import SimpleNamespace
        from common.yolo import training as yolo_training
        llamadas=[]
        class Modelo:
            def __init__(self,weights):
                self.weights=weights
            def train(self,**kwargs):
                llamadas.append(("train",kwargs))
                salida=Path(kwargs["project"])/kwargs["name"]
                (salida/"weights").mkdir(parents=True)
                (salida/"weights/best.pt").write_bytes(b"checkpoint de prueba")
                self.trainer=SimpleNamespace(save_dir=salida)
            def val(self,**kwargs):
                llamadas.append(("val",kwargs))
                return SimpleNamespace(results_dict={"metrics/mAP50(M)":.5})
        with tempfile.TemporaryDirectory() as temp:
            with patch("ultralytics.YOLO",Modelo), patch.object(yolo_training,"RESULTADOS",Path(temp)), patch.object(yolo_training,"seleccionar_dispositivo",return_value="0"):
                yolo_training.entrenar(Path(temp)/"dataset.yaml","yolo",50,"0",batch=8,workers=4,
                                       cache="ram",tile=512,imgsz=512)
            train,val=llamadas[0][1],llamadas[1][1]
            self.assertTrue(train["amp"])
            self.assertEqual(train["cache"],"ram")
            self.assertEqual(train["epochs"],50)
            for kwargs in (train,val):
                self.assertEqual(kwargs["device"],"0")
                self.assertEqual(kwargs["batch"],8)
                self.assertEqual(kwargs["workers"],4)
                self.assertEqual(kwargs["tile"],512)
                self.assertEqual(kwargs["imgsz"],512)


if __name__ == "__main__":
    unittest.main()
