#vivo.py

#Tablero en tiempo real (hecho con pyqtgraph) que ve el musicoterapeuta durante la sesión: la música, el ECG, la frecuencia cardiaca contra el tempo, la variabilidad cardiaca y el índice de sincronización.

# Antes del tablero se abre una ventana para registrar al participante (función pedir_participante).
#Teclas del tablero:
#  Espacio   marcar un evento              1   línea base           2   música
#  3         pausa                         4   fin de actividad
#  P         pitido de sincronización                               Q   guardar y salir
#El estado (LIBRE, EN TRANSICIÓN, SINCRONIZADO) se muestra en pantalla y en la barra de sincronización.
#La función retroalimentacion() es el punto donde, en una versión futura, se podría conectar una retroalimentación háptica (por ejemplo, un vibrador por BLE).

import os, re, time
from datetime import datetime
from collections import deque
import numpy as np
from .reloj import ahora
from . import analisis as A

# Título de la ventana, teclas que marcan cada tipo de evento y cómo se muestra cada uno
TITULO = 'Sincronización ECG y Música'
ETIQUETAS = {'1': 'linea_base', '2': 'musica', '3': 'pausa', '4': 'fin_actividad'}
NOMBRES = {'linea_base': 'Línea base', 'musica': 'Música', 'pausa': 'Pausa', 'fin_actividad': 'Fin de actividad'}

# Paleta (escogimos colores de EMBS)
EMBS = dict(negro='#000000', blanco='#ffffff', gris80='#58595b', gris60='#808285', gris40='#a7a9ac', gris20='#d1d3d4',
            morado='#772583', morado80='#96529a', morado60='#b17cb3', morado40='#cba7cc',
            azul='#00629b', azul60='#5d9cc3', cian='#00a3e0', cian60='#44c8f5',
            turquesa='#009ca6', turquesa60='#2bc3c9', petroleo='#007377', verde='#78be20', verde80='#94c956')
# Color de cada elemento del tablero
COL = dict(bg=EMBS['negro'], tx=EMBS['blanco'], tx2=EMBS['gris20'], mu=EMBS['gris40'], mu2=EMBS['gris60'],
           linea=EMBS['gris80'], audio=EMBS['morado60'], audio_fondo=EMBS['morado'], ecg=EMBS['verde'],
           fc=EMBS['verde'], tempo=EMBS['cian'], sync=EMBS['turquesa60'], acento=EMBS['morado'])
# Color de cada estado de sincronización
ESTADO_COL = {'SINCRONIZADO': EMBS['turquesa60'], 'EN TRANSICIÓN': EMBS['morado60'], 'LIBRE': EMBS['gris60']}
# Tipografías en orden de preferencia: se usa la primera que esté instalada
FUENTES_TXT = ['Avenir Next', 'Avenir', 'Futura', 'Gill Sans', 'Segoe UI', 'Inter', 'DejaVu Sans']
FUENTES_NUM = ['DIN Alternate', 'DIN Condensed', 'Bahnschrift', 'Avenir Next Condensed', 'Inter', 'DejaVu Sans']


def retroalimentacion(estado):
    #Se llama cada vez que cambia el estado de sincronización. Por ahora solo lo imprime; aquí se conectaría una retroalimentación háptica
    print(f'[{time.strftime("%H:%M:%S")}] estado: {estado}')


# Utilidades de estilo

def _rgb(h):
    #Convierte un color '#rrggbb' en una tupla (r, g, b)
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def _rgba(h, a):
    #Convierte un color '#rrggbb' y una transparencia en el texto 'rgba(r,g,b,a)' que entienden las hojas de estilo de Qt
    r, g, b = _rgb(h); return f'rgba({r},{g},{b},{a})'


def _familia(lista):
    #Devuelve la primera tipografía de la lista que esté instalada (o la de Qt por defecto si no hay ninguna)
    from pyqtgraph.Qt import QtGui
    try:
        disp = set(QtGui.QFontDatabase.families())
    except TypeError:
        # En algunas versiones de Qt hay que crear el objeto QFontDatabase primero.
        disp = set(QtGui.QFontDatabase().families())
    return next((f for f in lista if f in disp), QtGui.QFont().defaultFamily())


def _fuente(fam, pt, peso=None, espaciado=0.0):
    #Crea una fuente de Qt con familia, tamaño, grosor y espaciado entre letras
    from pyqtgraph.Qt import QtGui
    f = QtGui.QFont(fam); f.setPointSizeF(pt)
    if peso is not None: f.setWeight(peso)
    if espaciado: f.setLetterSpacing(QtGui.QFont.SpacingType.AbsoluteSpacing, espaciado)
    return f


def _label(texto, fuente, color, alin=None):
    #Crea una etiqueta de texto de Qt con fuente, color y alineación
    from pyqtgraph.Qt import QtWidgets
    l = QtWidgets.QLabel(texto); l.setFont(fuente); l.setStyleSheet(f'color:{color};background:transparent')
    if alin is not None: l.setAlignment(alin)
    return l


def _reloj(t):
    #Convierte segundos al formato HH:MM:SS
    t = max(0, int(t)); return f'{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}'


# Ventana de registro del participante

def pedir_participante(fuente_ecg='', fuente_audio='', codigo='', ruta_datos='datos'):
    #Ventana que aparece antes del tablero. Devuelve dict(codigo, sesion, grupo, observaciones, registrado), o None si se cancela
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
    app = pg.mkQApp(TITULO)
    # Fuente para textos y fuente para números
    ft, fn = _familia(FUENTES_TXT), _familia(FUENTES_NUM)
    W = QtGui.QFont.Weight
    app.setFont(_fuente(ft, 12))
    # Sugerimos el siguiente código libre mirando las carpetas que ya existen (si está P03, sugiere P04)
    previas = sorted(os.listdir(ruta_datos)) if os.path.isdir(ruta_datos) else []
    nums = [int(m.group(1)) for d in previas if (m := re.match(r'^P(\d+)_', d, re.I))]
    sugerido = codigo or f'P{(max(nums) + 1) if nums else 1:02d}'

    # Ventana y su hoja de estilos (fondo negro, campos grises, botones morados)
    dlg = QtWidgets.QDialog(); dlg.setObjectName('dlg'); dlg.setWindowTitle('Nueva sesión')
    dlg.setModal(True); dlg.setFixedWidth(560)
    campo = (f"background:{_rgba(EMBS['gris80'], 70)};color:{EMBS['blanco']};border:1px solid {EMBS['gris80']};"
             f"border-radius:8px;padding:10px 12px;selection-background-color:{EMBS['morado']}")
    dlg.setStyleSheet(
        f"QDialog#dlg{{background:{EMBS['negro']}}}"
        f"QLineEdit,QSpinBox{{{campo}}}"
        f"QLineEdit:focus,QSpinBox:focus{{border:1px solid {EMBS['morado60']}}}"
        f"QPushButton{{border-radius:8px;padding:11px 24px}}"
        f"QPushButton#opcion{{background:{_rgba(EMBS['gris80'], 70)};color:{EMBS['gris20']};"
        f"border:1px solid {EMBS['gris80']};padding:10px 0}}"
        f"QPushButton#opcion:checked{{background:{EMBS['morado']};color:{EMBS['blanco']};border:1px solid {EMBS['morado']}}}"
        f"QPushButton#opcion:hover:!checked{{border:1px solid {EMBS['gris60']}}}"
        f"QPushButton#primario{{background:{EMBS['morado']};color:{EMBS['blanco']};border:none}}"
        f"QPushButton#primario:hover{{background:{EMBS['morado80']}}}"
        f"QPushButton#secundario{{background:transparent;color:{EMBS['gris20']};border:1px solid {EMBS['gris80']}}}"
        f"QPushButton#secundario:hover{{border:1px solid {EMBS['gris60']}}}")
    # Encabezado: barrita morada, título y subtítulo
    v = QtWidgets.QVBoxLayout(dlg); v.setContentsMargins(36, 32, 36, 28); v.setSpacing(0)
    barra = QtWidgets.QFrame(); barra.setFixedSize(44, 4); barra.setStyleSheet(f"background:{EMBS['morado']};border:none")
    v.addWidget(barra); v.addSpacing(18)
    v.addWidget(_label('Nueva sesión', _fuente(ft, 24, W.DemiBold), EMBS['blanco'])); v.addSpacing(4)
    v.addWidget(_label('Registra al participante antes de iniciar la adquisición.', _fuente(ft, 12), EMBS['gris40']))
    v.addSpacing(26)

    def rotulo(t):
        #Rótulo pequeño en mayúsculas que va encima de cada campo
        return _label(t.upper(), _fuente(ft, 9.5, W.DemiBold, 1.2), EMBS['gris40'])

    # Campo del código: solo letras, números, guion y guion bajo (máximo 24 caracteres)
    cod = QtWidgets.QLineEdit(sugerido); cod.setFont(_fuente(fn, 22, W.Bold)); cod.setMaxLength(24)
    cod.setValidator(QtGui.QRegularExpressionValidator(QtCore.QRegularExpression(r'[A-Za-z0-9_-]{1,24}')))
    # Campo del número de sesión (de 1 a 99, sin flechas)
    ses = QtWidgets.QSpinBox(); ses.setRange(1, 99); ses.setFont(_fuente(fn, 22, W.Bold))
    ses.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)
    ses.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    # Botones para escoger el grupo. Solo uno puede estar activo a la vez; por defecto queda el grupo A
    grupo = QtWidgets.QButtonGroup(dlg); fila_g = QtWidgets.QHBoxLayout(); fila_g.setSpacing(8)
    for i, t in enumerate(['A', 'B', 'Piloto', 'Prueba técnica']):
        b = QtWidgets.QPushButton(t); b.setObjectName('opcion'); b.setCheckable(True); b.setChecked(i == 0)
        b.setAutoDefault(False); b.setFont(_fuente(ft, 12, W.DemiBold)); b.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        grupo.addButton(b, i); fila_g.addWidget(b, 1 if i < 2 else 2)
    notas = QtWidgets.QLineEdit(); notas.setPlaceholderText('Opcional'); notas.setFont(_fuente(ft, 13))
    # Cuadrícula con los campos: código y sesión en la primera fila, grupo y observaciones debajo
    g = QtWidgets.QGridLayout(); g.setHorizontalSpacing(16); g.setVerticalSpacing(8)
    g.addWidget(rotulo('Código del participante'), 0, 0); g.addWidget(rotulo('Sesión'), 0, 1)
    g.addWidget(cod, 1, 0); g.addWidget(ses, 1, 1)
    g.setRowMinimumHeight(2, 12)
    g.addWidget(rotulo('Grupo'), 3, 0, 1, 2); g.addLayout(fila_g, 4, 0, 1, 2)
    g.setRowMinimumHeight(5, 12)
    g.addWidget(rotulo('Observaciones'), 6, 0, 1, 2); g.addWidget(notas, 7, 0, 1, 2)
    g.setColumnStretch(0, 3); g.setColumnStretch(1, 1)
    v.addLayout(g)

    def sugerir_sesion(txt):
        # Cada vez que cambia el código, pone en el campo de sesión el siguiente número libre para ese participante
        pref = re.escape(txt.strip().upper() + '_S')
        s = [int(m.group(1)) for d in previas if (m := re.match(pref + r'(\d+)_', d.upper()))]
        ses.setValue(max(s) + 1 if s else 1)
    cod.textChanged.connect(sugerir_sesion); sugerir_sesion(sugerido)

    # Línea separadora y, debajo, de dónde viene el ECG y el audio (con un punto de color para cada uno)
    v.addSpacing(26)
    sep = QtWidgets.QFrame(); sep.setFixedHeight(1); sep.setStyleSheet(f"background:{EMBS['gris80']};border:none")
    v.addWidget(sep); v.addSpacing(16)
    fu = QtWidgets.QGridLayout(); fu.setHorizontalSpacing(12); fu.setVerticalSpacing(8)
    for i, (k, val, c) in enumerate([('ECG', fuente_ecg, EMBS['verde']), ('Audio', fuente_audio, EMBS['morado60'])]):
        p = QtWidgets.QFrame(); p.setFixedSize(8, 8); p.setStyleSheet(f'background:{c};border-radius:4px')
        fu.addWidget(p, i, 0); fu.addWidget(_label(k, _fuente(ft, 11, W.DemiBold), EMBS['gris20']), i, 1)
        fu.addWidget(_label(val, _fuente(ft, 11), EMBS['gris40']), i, 2)
    fu.setColumnStretch(2, 1); v.addLayout(fu)
    v.addSpacing(8)
    # Etiqueta para mostrar errores (por ejemplo, si el código está vacío)
    error = _label('', _fuente(ft, 11), EMBS['morado60']); v.addWidget(error); v.addSpacing(14)
    # Botones de Cancelar e Iniciar sesión, alineados a la derecha
    bot = QtWidgets.QHBoxLayout(); bot.addStretch(1)
    cancelar = QtWidgets.QPushButton('Cancelar'); cancelar.setObjectName('secundario'); cancelar.setAutoDefault(False)
    iniciar = QtWidgets.QPushButton('Iniciar sesión'); iniciar.setObjectName('primario'); iniciar.setDefault(True)
    for b in (cancelar, iniciar):
        b.setFont(_fuente(ft, 12, W.DemiBold)); b.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
    bot.addWidget(cancelar); bot.addSpacing(10); bot.addWidget(iniciar); v.addLayout(bot)

    def aceptar():
        #Revisa que el código no esté vacío antes de cerrar la ventana
        if not cod.text().strip():
            error.setText('Escribe el código del participante.'); cod.setFocus(); return
        dlg.accept()
    cancelar.clicked.connect(dlg.reject); iniciar.clicked.connect(aceptar)
    cod.setFocus(); cod.selectAll()
    # Mostramos la ventana y esperamos. Si se cancela, devolvemos None.
    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return dict(codigo=cod.text().strip().upper(), sesion=ses.value(), grupo=grupo.checkedButton().text(),
                observaciones=notas.text().strip(), registrado=datetime.now().isoformat(timespec='seconds'))


# Motor de cálculo en vivo

class MotorVivo:
    #Aplica los mismos algoritmos del análisis posterior (analisis.py), pero sobre ventanas cortas y recientes

    def __init__(self, grab, cfg_an, cfg_ecg):
        self.g, self.cfg, self.ce = grab, cfg_an, cfg_ecg
        # Horas de los latidos y de los pulsos musicales detectados hasta ahora
        self.t_r, self.t_b = [], []     
        # Tempo actual, FC actual y último resultado del índice           
        self.bpm = self.hr = self.res = None            
        self.hay_musica, self.conf = False, 0.0
        # Variabilidad de la frecuencia cardiaca (ms)
        self.rmssd = self.sdnn = None
        # Historia de 1 dato por segundo (hasta 1 hora) para las gráficas de tendencia                   
        self.hist = deque(maxlen=3600)                  
        self.estado, self._t_hist, self._t_umb, self.umbral = 'SIN DATOS', 0, 0, None
        # Microvoltios por cuenta
        self.lsb = cfg_ecg['lsb_v'] / cfg_ecg['ganancia_ina'] * 1e6   

    def t_ahora(self):
        #Segundos desde que empezó la grabación
        return ahora() - self.g.t0

    def _audio(self):
        #Analiza los últimos 8 s de música: decide si hay música, estima el tempo y agrega los pulsos nuevos
        # La música es el estímulo si lo hay; si no, el micrófono
        a = self.g.estimulo if self.g.estimulo is not None else self.g.audio   
        x, n0 = a.anillo.ultimos(int(8 * a.fs))
        # Todavía no hay suficiente audio
        if len(x) < 3 * a.fs or not a.ult_marca: return                       
        env, nivel, centro = A.envolvente_onsets(x, a.fs)
        t_env = a.tiempo(n0 + centro) - self.g.t0
        # Una sola ventana que cubre todo el tramo (por eso paso_s es enorme)
        _, bpm, conf = A.tempo_ventanas(env, 100, np.ones(len(env), bool), self.cfg['bpm_min'], self.cfg['bpm_max'],
                                        self.cfg['tempo_ref'], ventana_s=len(env) / 100 - 0.05, paso_s=100)
        # Nivel en dBFS de los últimos 2 s
        lv = 20 * np.log10(np.sqrt(np.mean(x[-int(2 * a.fs):] ** 2)) + 1e-12)       
        self.conf = float(conf[0]) if len(conf) else 0.0
        # Decimos que hay música cuando suena lo suficientemente fuerte Y además es rítmica (autocorrelación de los ataques)
        self.hay_musica = lv > self.cfg.get('umbral_musica_dbfs', -50) and self.conf > self.cfg.get('umbral_ritmo', 0.15)
        if not self.hay_musica or not len(bpm) or np.isnan(bpm[0]): self.bpm = None; return
        # Tempo suavizado: 70 % del valor anterior y 30 % del nuevo, para que el número no salte tanto
        self.bpm = bpm[0] if self.bpm is None else 0.7 * self.bpm + 0.3 * bpm[0]
        pb = A.seguir_pulsos(env, 100, np.full(len(env), self.bpm))
        per = 60 / self.bpm
        # Agregamos solo los pulsos nuevos: que no estén en los últimos 0.3 s (todavía pueden cambiar) y que estén al menos a 0.6 períodos del último pulso guardado
        for tb in t_env[pb]:
            if tb < t_env[-1] - 0.3 and (not self.t_b or tb > self.t_b[-1] + 0.6 * per):
                self.t_b.append(float(tb))

    def _ecg(self):
        #Analiza los últimos 10 s de ECG: filtra, detecta los picos R nuevos y calcula la FC y la variabilidad
        
        # fs estimada en vivo (o la nominal al principio)
        g = self.g; fs = g.reloj_ecg.info.get('fs', self.ce['fs_nominal'])   
        v, _ = g.anillo_ecg.ultimos(int(10 * fs)); n, _ = g.anillo_n.ultimos(int(10 * fs))
        if len(v) < 3 * fs: return
        t = g.reloj_ecg.tiempo(n) - g.t0
        y = A.filtrar_ecg(v.astype(float) * self.lsb, fs, self.cfg['red_electrica'])
        # Lo que se dibuja en la gráfica del ECG
        self.ecg_vista = (t, y)                          
        try:
            p, d = A.detectar_r(y, fs)
        except Exception:
            return
        # Hora de cada pico R (con la corrección fraccionaria)
        tr = np.interp(p + d, np.arange(len(t)), t)      
        # Agregamos solo los picos nuevos, lejos de los bordes de la ventana y al menos 0.3 s después del último
        for x in tr:
            if t[0] + 0.5 < x < t[-1] - 0.4 and (not self.t_r or x > self.t_r[-1] + 0.3):
                self.t_r.append(float(x))
        # FC actual: mediana de los últimos 5 intervalos RR válidos
        rr = np.diff(self.t_r[-6:])
        rr = rr[(rr > 0.3) & (rr < 2)]
        self.hr = 60 / np.median(rr) if len(rr) else None
        # Variabilidad de la frecuencia cardiaca (VFC) con los latidos de los últimos 60 s
        if len(self.t_r) > 10:
            tr60 = np.array(self.t_r); tr60 = tr60[tr60 > tr60[-1] - 60]
            # Descarta latidos atípicos o artefactos.
            rr60, ok = A.limpiar_rr(tr60)   
            # Diferencias entre latidos válidos consecutivos.                 
            dd = np.diff(rr60)[ok[1:] & ok[:-1]]             
            if ok.sum() > 8 and len(dd) > 5:
                self.rmssd = 1e3 * np.sqrt(np.mean(dd ** 2))
                self.sdnn = 1e3 * np.std(rr60[ok], ddof=1)

    def actualizar(self):
        #Se llama cada 250 ms: actualiza la música, el ECG, el índice de sincronización y el estado
        self._audio(); self._ecg()
        # Se trabaja medio segundo atrás para que ya hayan llegado los datos
        tn = self.t_ahora() - 0.5                         
        hist_s = (self.t_r[-1] - self.t_r[0]) if len(self.t_r) > 2 else 0
        # El umbral con surrogados se recalcula cada 5 s (es lo más costoso)
        nuevo_umb = tn - self._t_umb > 5                  
        self.res = A.gamma_ventana(np.array(self.t_r), np.array(self.t_b), tn, self.cfg['ventana_sync_s'],
                                   n_surr=100 if nuevo_umb else 0, historia=hist_s) if self.hay_musica and len(self.t_b) > 10 else None
        if self.res and self.res['umbral'] is not None:
            self.umbral, self._t_umb = self.res['umbral'], tn
        # Mientras no haya umbral calculado se usa 0.6
        u = self.umbral if self.umbral is not None else 0.6
        # Estado según gamma: SINCRONIZADO si supera el umbral (y al menos 0.5), EN TRANSICIÓN si supera el 70 % del umbral
        if not self.hay_musica: e = 'SIN MÚSICA'
        elif self.res is None: e = 'CALCULANDO'
        elif self.res['gamma'] > max(u, 0.5): e = 'SINCRONIZADO'
        elif self.res['gamma'] > 0.7 * u: e = 'EN TRANSICIÓN'
        else: e = 'LIBRE'
        if e != self.estado: retroalimentacion(e)
        self.estado = e
        # Una vez por segundo guardamos en la historia: tiempo, FC, tempo, gamma y RMSSD
        if tn - self._t_hist >= 1:
            self._t_hist = tn
            self.hist.append((tn, self.hr or np.nan, self.bpm if self.hay_musica and self.bpm else np.nan,
                              self.res['gamma'] if self.res else np.nan, self.rmssd or np.nan))


# Tablero

def lanzar(grab, cfg_an, cfg_ecg, participante=None, captura=None, pitidos_fin=0):
    # Abre el tablero y se queda ahí hasta que se cierre la ventana. Al cerrarla se guarda la sesión. captura: (segundos, ruta_png) para tomar una captura de pantalla automática y cerrar (se usó para documentar)
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
    app = pg.mkQApp(TITULO)
    pg.setConfigOptions(antialias=True, background=COL['bg'], foreground=COL['mu'])
    ft, fn = _familia(FUENTES_TXT), _familia(FUENTES_NUM)
    W, AL, DASH = QtGui.QFont.Weight, QtCore.Qt.AlignmentFlag, QtCore.Qt.PenStyle.DashLine
    app.setFont(_fuente(ft, 12))
    mot = MotorVivo(grab, cfg_an, cfg_ecg)
    part = participante or dict(codigo=os.path.basename(grab.ruta))
    # Texto del último evento marcado (se muestra en el panel derecho)
    ultimo = {'txt': 'Ninguno'}                          

    class Ventana(QtWidgets.QMainWindow):
        def closeEvent(self, ev):
            # Al cerrar: se detienen los temporizadores, se piden los pitidos de cierre (si aplica) y se guarda todo
            timer.stop(); tproc.stop()
            if pitidos_fin: grab.pitidos(pitidos_fin, esperar=True); time.sleep(0.8)
            print('\nSesión guardada en', grab.detener()); ev.accept()

    # Ventana principal con fondo negro. "exterior" contiene el cuerpo y la franja morada de abajo
    win = Ventana()
    win.setWindowTitle(f"{TITULO} ({part['codigo']}" + (f", sesión {part['sesion']})" if part.get('sesion') else ')'))
    win.resize(1480, 900); win.setStyleSheet(f"QMainWindow{{background:{COL['bg']}}}")
    cen = QtWidgets.QWidget(); cen.setObjectName('central'); win.setCentralWidget(cen)
    cen.setStyleSheet(f"QWidget#central{{background:{COL['bg']}}}")
    exterior = QtWidgets.QVBoxLayout(cen); exterior.setContentsMargins(0, 0, 0, 0); exterior.setSpacing(0)
    raiz = QtWidgets.QVBoxLayout(); raiz.setContentsMargins(24, 18, 24, 14); raiz.setSpacing(14)
    exterior.addLayout(raiz, 1)

    # Encabezado: título a la izquierda; participante, sesión, grupo y tiempo de grabación a la derecha
    cab = QtWidgets.QHBoxLayout(); cab.setSpacing(14); raiz.addLayout(cab)
    tit = QtWidgets.QVBoxLayout(); tit.setSpacing(0)
    tit.addWidget(_label(TITULO, _fuente(ft, 18, W.DemiBold), COL['tx']))
    tit.addWidget(_label('Visualización de señales fisiológicas en musicoterapia', _fuente(ft, 10.5), COL['mu']))
    cab.addLayout(tit); cab.addStretch(1)

    def dato_cab(rotulo, valor):
        #Agrega al encabezado un dato con su rótulo pequeño arriba. Devuelve la etiqueta del valor
        c = QtWidgets.QVBoxLayout(); c.setSpacing(0)
        c.addWidget(_label(rotulo.upper(), _fuente(ft, 8.5, W.DemiBold, 1.2), COL['mu2']))
        l = _label(valor, _fuente(fn, 17, W.Bold), COL['tx']); c.addWidget(l)
        cab.addLayout(c); cab.addSpacing(16); return l
    dato_cab('Participante', part['codigo'])
    if part.get('sesion'): dato_cab('Sesión', str(part['sesion']))
    if part.get('grupo'): dato_cab('Grupo', part['grupo'])
    sepv = QtWidgets.QFrame(); sepv.setFixedSize(1, 38); sepv.setStyleSheet(f"background:{COL['linea']};border:none")
    cab.addWidget(sepv); cab.addSpacing(6)
    # Indicador de grabación: un punto que parpadea y el reloj de la sesión
    rec = QtWidgets.QVBoxLayout(); rec.setSpacing(0)
    fila_rec = QtWidgets.QHBoxLayout(); fila_rec.setSpacing(6)
    punto = QtWidgets.QFrame(); punto.setFixedSize(8, 8)
    fila_rec.addWidget(punto); fila_rec.addWidget(_label('GRABANDO', _fuente(ft, 8.5, W.DemiBold, 1.2), COL['mu2']))
    fila_rec.addStretch(1); rec.addLayout(fila_rec)
    l_tiempo = _label('00:00:00', _fuente(fn, 17, W.Bold), COL['tx']); rec.addWidget(l_tiempo)
    cab.addLayout(rec)

    # Zona de gráficas (izquierda): música, ECG y tendencia de FC contra tempo
    cuerpo = QtWidgets.QHBoxLayout(); cuerpo.setSpacing(20); raiz.addLayout(cuerpo, 1)
    glw = pg.GraphicsLayoutWidget(); glw.setBackground(COL['bg']); glw.ci.layout.setSpacing(16)
    cuerpo.addWidget(glw, 1)
    f_eje = _fuente(ft, 9.5)
    # Ayudas para escribir partes del título en gris o en color
    gris = lambda t: f"<span style='color:{COL['mu2']}'>{t}</span>"
    color = lambda t, c: f"<span style='color:{c};font-weight:600'>{t}</span>"

    def estilo(p, html, unidad=None, valores_x=True, valores_y=True):
        #Aplica el mismo estilo a cada gráfica: título a la izquierda, rejilla, ejes grises y sin menús
        p.setTitle(f"<span style='font-size:11pt;color:{COL['tx2']}'>{html}</span>", justify='left')
        p.showGrid(x=True, y=True, alpha=0.45)
        for lado in ('left', 'bottom'):
            ax = p.getAxis(lado); ax.setPen(pg.mkPen(COL['linea'])); ax.setTextPen(pg.mkPen(COL['mu']))
            ax.setStyle(tickFont=f_eje, tickTextOffset=6); ax.enableAutoSIPrefix(False)
        p.getAxis('left').setWidth(60)
        p.getAxis('bottom').setStyle(showValues=valores_x); p.getAxis('left').setStyle(showValues=valores_y)
        if unidad: p.setLabel('left', unidad, **{'color': COL['mu2'], 'font-size': '9pt'})
        p.setMenuEnabled(False); p.hideButtons()

    # Gráfica 1: señal musical de los últimos 10 s, con los pulsos detectados en líneas punteadas
    p_a = glw.addPlot(row=0, col=0)
    origen = 'estímulo por audífonos' if grab.estimulo is not None else 'micrófono'
    estilo(p_a, f"<span style='font-weight:600'>Señal musical</span>&nbsp;&nbsp;{gris(origen + ', últimos 10 s')}"
                f"&nbsp;&nbsp;&nbsp;&nbsp;{color('- - -', COL['tempo'])}&nbsp;{gris('pulso detectado')}",
           'Amplitud', valores_x=False, valores_y=False)
    # Gráfica 2: ECG de los últimos 10 s. Comparte el eje X con la de música para que queden alineadas
    p_e = glw.addPlot(row=1, col=0); p_e.setXLink(p_a)
    estilo(p_e, f"<span style='font-weight:600'>Electrocardiograma</span>&nbsp;&nbsp;{gris('circuito propio, últimos 10 s')}", 'µV')
    # Gráfica 3: FC y tempo de los últimos 3 minutos
    p_t = glw.addPlot(row=2, col=0)
    estilo(p_t, f"{color('Frecuencia cardiaca', COL['fc'])}&nbsp;{gris('y')}&nbsp;{color('tempo musical', COL['tempo'])}"
                f"&nbsp;&nbsp;{gris('últimos 3 min')}", 'por minuto')
    p_t.setLabel('bottom', 'Tiempo de sesión (s)', **{'color': COL['mu2'], 'font-size': '9pt'})
    # Alturas relativas de las 3 gráficas.
    for i, k in enumerate((2, 3, 3)): glw.ci.layout.setRowStretchFactor(i, k)   
    # Curvas que se actualizan en redibujar(). La música se dibuja como envolvente rellena (positiva y negativa)
    br = pg.mkBrush(*_rgb(COL['audio_fondo']), 190)
    c_a = p_a.plot(pen=pg.mkPen(COL['audio'], width=1), fillLevel=0, brush=br)
    c_a2 = p_a.plot(pen=pg.mkPen(COL['audio'], width=1), fillLevel=0, brush=br)
    c_ab = p_a.plot(pen=pg.mkPen(COL['tempo'], width=1.4, style=DASH), connect='pairs')
    c_e = p_e.plot(pen=pg.mkPen(COL['ecg'], width=1.6))
    c_eb = p_e.plot(pen=pg.mkPen(color=(*_rgb(COL['tempo']), 150), width=1, style=DASH), connect='pairs')
    # Triángulos en los picos R
    s_r = pg.ScatterPlotItem(size=8, brush=pg.mkBrush(COL['tx']), pen=None, symbol='t'); p_e.addItem(s_r)   
    c_hr = p_t.plot(pen=pg.mkPen(COL['fc'], width=2.4))
    c_bpm = p_t.plot(pen=pg.mkPen(COL['tempo'], width=2.4))

    # Panel derecho con las tarjetas de números
    der_w = QtWidgets.QWidget(); der_w.setFixedWidth(340); cuerpo.addWidget(der_w)
    der = QtWidgets.QVBoxLayout(der_w); der.setContentsMargins(0, 0, 0, 0); der.setSpacing(10)

    def tarjeta(titulo, c, unidad):
        #Crea una tarjeta con título, un número grande de color y su unidad. Devuelve las etiquetas del número y de la unidad
        fr = QtWidgets.QFrame(); fr.setObjectName('tarjeta')
        fr.setStyleSheet(f"QFrame#tarjeta{{background:{_rgba(EMBS['gris80'], 60)};border-radius:10px}}")
        v = QtWidgets.QVBoxLayout(fr); v.setContentsMargins(18, 12, 18, 10); v.setSpacing(0)
        f1 = QtWidgets.QHBoxLayout(); f1.setSpacing(8)
        m = QtWidgets.QFrame(); m.setFixedSize(8, 8); m.setStyleSheet(f'background:{c};border-radius:4px')
        f1.addWidget(m); f1.addWidget(_label(titulo.upper(), _fuente(ft, 9, W.DemiBold, 1.2), COL['mu'])); f1.addStretch(1)
        v.addLayout(f1)
        f2 = QtWidgets.QHBoxLayout(); f2.setSpacing(8)
        n = _label('--', _fuente(fn, 34, W.Bold), c); u = _label(unidad, _fuente(ft, 11, W.Medium), COL['mu2'])
        f2.addWidget(n, 0, AL.AlignBottom); f2.addWidget(u, 0, AL.AlignBottom); f2.addStretch(1)
        v.addLayout(f2); der.addWidget(fr); return n, u
    l_fc, _ = tarjeta('Frecuencia cardiaca', COL['fc'], 'lpm')
    # Tarjeta de variabilidad cardiaca: RMSSD como número grande, SDNN al lado del título y una minigráfica de los últimos 3 min
    COL_VFC = EMBS['verde80']
    l_vfc, _ = tarjeta('Variabilidad cardiaca', COL_VFC, 'ms RMSSD')
    caja_vfc = l_vfc.parentWidget().layout()
    l_sdnn = _label('SDNN --', _fuente(ft, 9.5), COL['mu2'])
    # SDNN a la derecha del título
    caja_vfc.itemAt(0).layout().addWidget(l_sdnn)                      
    spark = pg.PlotWidget(background=(21, 21, 21)); spark.setFixedHeight(34)
    spark.hideAxis('left'); spark.hideAxis('bottom'); spark.setMouseEnabled(False, False)
    spark.setMenuEnabled(False); spark.hideButtons()
    c_vfc = spark.plot(pen=pg.mkPen(COL_VFC, width=1.6))
    # Quita el espacio que había al final de la fila
    fila_num = caja_vfc.itemAt(1).layout(); fila_num.takeAt(fila_num.count() - 1)  
    # Y pone la minigráfica junto al número 
    fila_num.addSpacing(10); fila_num.addWidget(spark, 1, AL.AlignBottom)          
    l_bpm, _ = tarjeta('Tempo musical', COL['tempo'], 'BPM')
    l_g, l_gu = tarjeta('Índice de sincronización', COL['sync'], '')
    # Recuadro grande con el estado actual (LIBRE, EN TRANSICIÓN, SINCRONIZADO, etc)
    estado = _label('SIN DATOS', _fuente(ft, 15, W.DemiBold, 2.0), COL['mu'], AL.AlignCenter)
    estado.setMinimumHeight(52); der.addWidget(estado)

    class BarraSync(QtWidgets.QWidget):
        #Barra de sincronización tipo slider: se llena según gamma y cambia de gris (libre) a morado (en transición) a turquesa (sincronizado)

        def __init__(self):
            super().__init__(); self.setFixedHeight(56)
            self.valor, self.umbral = 0.0, 0.6

        def color(self, g):
            #Color de la barra para un valor g de gamma, interpolando entre los colores de cada estado
            # Usa los mismos cortes que el estado: LIBRE gris, EN TRANSICIÓN morado, SINCRONIZADO turquesa.
            u, us = self.umbral, max(self.umbral, 0.5)
            paradas = [(0.0, EMBS['gris80']), (0.7 * u - 0.04, EMBS['gris60']), (0.7 * u + 0.02, EMBS['morado60']),
                       (us - 0.04, EMBS['morado60']), (us + 0.02, EMBS['turquesa60']), (1.0, EMBS['turquesa60'])]
            for (x0, c0), (x1, c1) in zip(paradas[:-1], paradas[1:]):
                if g <= x1:
                    f = (g - x0) / (x1 - x0) if x1 > x0 else 1.0
                    a, b = _rgb(c0), _rgb(c1)
                    return QtGui.QColor(*[int(a[i] + f * (b[i] - a[i])) for i in range(3)])
            return QtGui.QColor(paradas[-1][1])

        def actualizar(self, gamma, umbral):
            #Recibe el gamma y el umbral nuevos. La barra se mueve un 20 % hacia el valor nuevo en cada cuadro, para que se vea suave
            self.umbral = umbral
            self.valor += 0.2 * (min(max(gamma, 0.0), 1.0) - self.valor)
            self.update()

        def paintEvent(self, ev):
            #Dibuja la barra: fondo gris, parte llena de color, línea blanca en el umbral y los textos
            p = QtGui.QPainter(self); p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            w, y, h = self.width(), 18, 20
            p.setPen(QtCore.Qt.PenStyle.NoPen)
            p.setBrush(QtGui.QColor(*_rgb(EMBS['gris80']), 70))
            p.drawRoundedRect(QtCore.QRectF(0, y, w, h), h / 2, h / 2)
            if self.valor > 0.005:
                p.setBrush(self.color(self.valor))
                p.drawRoundedRect(QtCore.QRectF(0, y, max(h, w * self.valor), h), h / 2, h / 2)
            # Línea blanca vertical en la posición del umbral de significancia.
            xu = w * max(self.umbral, 0.5)
            p.setPen(QtGui.QPen(QtGui.QColor(EMBS['blanco']), 2))
            p.drawLine(QtCore.QPointF(xu, y - 3), QtCore.QPointF(xu, y + h + 3))
            p.setFont(_fuente(ft, 9)); p.setPen(QtGui.QColor(COL['mu']))
            xc = min(max(xu, 30), w - 30)
            p.drawText(QtCore.QRectF(xc - 40, 0, 80, 14), 'umbral', QtGui.QTextOption(AL.AlignHCenter | AL.AlignVCenter))
            p.setPen(QtGui.QColor(COL['mu2']))
            p.drawText(QtCore.QRectF(0, y + h + 4, w, 14), 'Libre', QtGui.QTextOption(AL.AlignLeft))
            p.drawText(QtCore.QRectF(0, y + h + 4, w, 14), 'Sincronizado', QtGui.QTextOption(AL.AlignRight))
            p.end()

    der.addWidget(_label('NIVEL DE SINCRONIZACIÓN', _fuente(ft, 9, W.DemiBold, 1.2), COL['mu']))
    barra_sync = BarraSync(); der.addWidget(barra_sync)

    # Tabla pequeña con datos técnicos de la grabación (archivo, audio, calidad del ECG, umbral, último evento)
    sep = QtWidgets.QFrame(); sep.setFixedHeight(1); sep.setStyleSheet(f"background:{COL['linea']};border:none")
    der.addWidget(sep)
    grid = QtWidgets.QGridLayout(); grid.setContentsMargins(2, 4, 2, 0); grid.setHorizontalSpacing(10); grid.setVerticalSpacing(4)
    filas = ['Archivo', 'Audio', 'Nivel de audio', 'ECG', 'Frecuencia real ECG', 'Jitter BLE (p95)',
             'Muestras perdidas', 'Umbral de γ', 'Pitidos de sincronización', 'Último evento']
    vals = {}
    for i, k in enumerate(filas):
        grid.addWidget(_label(k, _fuente(ft, 9.5), COL['mu2']), i, 0)
        vals[k] = _label('', _fuente(ft, 9.5, W.Medium), COL['tx2'], AL.AlignRight | AL.AlignVCenter)
        grid.addWidget(vals[k], i, 1)
    grid.setColumnStretch(1, 1); der.addLayout(grid); der.addStretch(1)

    # Pie de la ventana: recordatorio de las teclas
    pie = QtWidgets.QHBoxLayout(); pie.setSpacing(6); raiz.addLayout(pie)
    for k, d in [('Espacio', 'Evento'), ('1', 'Línea base'), ('2', 'Música'), ('3', 'Pausa'), ('4', 'Fin de actividad'),
                 ('P', 'Pitido de sincronización'), ('Q', 'Guardar y salir')]:
        tk = QtWidgets.QLabel(k); tk.setFont(_fuente(ft, 9, W.DemiBold))
        tk.setStyleSheet(f"color:{COL['tx2']};border:1px solid {COL['linea']};border-radius:4px;padding:1px 7px;background:transparent")
        pie.addWidget(tk); pie.addWidget(_label(d, _fuente(ft, 9.5), COL['mu2'])); pie.addSpacing(14)
    pie.addStretch(1)

    # Franja morada en la parte de abajo con el nombre de la herramienta
    franja = QtWidgets.QFrame(); franja.setObjectName('franja'); franja.setFixedHeight(34)
    franja.setStyleSheet(f"QFrame#franja{{background:{COL['acento']}}}")
    fl = QtWidgets.QHBoxLayout(franja); fl.setContentsMargins(24, 0, 24, 0)
    fl.addWidget(_label('Herramienta para musicoterapia. EMBS Uniandes', _fuente(ft, 10.5, W.DemiBold, 0.6), COL['tx']))
    fl.addStretch(1)
    exterior.addWidget(franja)

    # Teclas y eventos
    def marcar(et):
        #Guarda un evento en la sesión y dibuja una línea vertical con su nombre en la gráfica de FC y tempo
        t = grab.marcar(et)
        nombre = NOMBRES.get(et, et.replace('_', ' ').capitalize())
        ultimo['txt'] = f'{nombre} ({_reloj(t)})'; print(f'{nombre}: {_reloj(t)}')
        ln = pg.InfiniteLine(pos=t, angle=90, pen=pg.mkPen(EMBS['morado60'], width=1, style=DASH),
                             label=nombre, labelOpts=dict(position=0.9, color=EMBS['morado40'], movable=False))
        ln.label.setFont(_fuente(ft, 9.5, W.DemiBold)); p_t.addItem(ln)

    def pitido():
        #Pide un pitido al ESP32 (solo funciona con el firmware de referencia, ViewEXG no tiene buzzer)
        grab.pitidos(1); ultimo['txt'] = f'Pitido ({_reloj(grab.duracion())})'
    # QShortcut está en QtGui en Qt6 y en QtWidgets en Qt5. Así funciona con las dos
    QShortcut = getattr(QtGui, 'QShortcut', None) or QtWidgets.QShortcut
    atajos = [('Space', lambda: marcar(f'evento_{len(grab.eventos) + 1}')), ('P', pitido), ('Q', win.close)]
    atajos += [(k, (lambda e=e: marcar(e))) for k, e in ETIQUETAS.items()]
    for tecla, fn_ in atajos:
        QShortcut(QtGui.QKeySequence(tecla), win, activated=fn_)

    def verticales(ts, y0, y1):
        #Prepara datos para dibujar líneas verticales en los tiempos ts, de y0 a y1 (se usa con connect='pairs')
        ts = np.asarray(ts); return np.repeat(ts, 2), np.tile([y0, y1], len(ts))
    # Último estado dibujado, para no repintar el recuadro si no cambió
    est_prev = {'e': None}                                   

    def redibujar():
        #Se llama cada 50 ms (20 cuadros por segundo) y actualiza todas las gráficas y los números
        # Se muestran los últimos 10 s, con 0.3 s de margen
        tn = mot.t_ahora() - 0.3; t_ini = tn - 10            
        a = grab.audio; fm = grab.estimulo if grab.estimulo is not None else a
        # Música: para no dibujar 48 000 puntos por segundo, se toma el máximo absoluto en bloques (unos 200 puntos por segundo)
        x, n0 = fm.anillo.ultimos(int(10 * fm.fs))
        if len(x) > 1000 and fm.ult_marca:
            q = max(1, int(fm.fs / 200)); k = len(x) // q * q; mx = np.abs(x[:k]).reshape(-1, q).max(1)
            t = fm.tiempo(n0 + np.arange(0, k, q) + q // 2) - grab.t0
            c_a.setData(t, mx); c_a2.setData(t, -mx)
            yb = max(0.05, float(mx.max()))
            tb = [b for b in mot.t_b if b > t_ini]; c_ab.setData(*verticales(tb, -yb, yb))
        # ECG filtrado, triángulos en los R y líneas de los pulsos musicales encima
        if hasattr(mot, 'ecg_vista'):
            t, y = mot.ecg_vista; c_e.setData(t, y)
            tr = np.array([r for r in mot.t_r if r > t_ini])
            if len(tr): s_r.setData(tr, np.interp(tr, t, y) + 0.06 * np.ptp(y))
            lo, hi = np.percentile(y, [1, 99.8])
            tb = [b for b in mot.t_b if b > t_ini]; c_eb.setData(*verticales(tb, lo, hi))
        p_a.setXRange(t_ini, tn, padding=0)
        # Tendencia de FC y tempo de los últimos 3 minutos (180 s)
        if mot.hist:
            h = np.array(mot.hist); s = h[:, 0] > tn - 180
            c_hr.setData(h[s, 0], h[s, 1], connect='finite'); c_bpm.setData(h[s, 0], h[s, 2], connect='finite')
        p_t.setXRange(max(0, tn - 180), max(30, tn), padding=0.01)
        # Números de las tarjetas. Si todavía no hay dato, se muestran dos guiones
        l_fc.setText(f'{mot.hr:.0f}' if mot.hr else '--')
        l_bpm.setText(f'{mot.bpm:.0f}' if mot.bpm and mot.hay_musica else '--')
        r = mot.res
        l_g.setText(f"{r['gamma']:.2f}" if r else '--'); l_gu.setText(f"relación {r['n']}:{r['m']}" if r else '')
        # El recuadro del estado solo se repinta cuando el estado cambia
        if mot.estado != est_prev['e']:
            est_prev['e'] = mot.estado; c = ESTADO_COL.get(mot.estado, COL['mu'])
            estado.setText(mot.estado)
            estado.setStyleSheet(f"background:{_rgba(c, 38)};color:{c};border:1.5px solid {c};border-radius:10px")
        barra_sync.actualizar(r['gamma'] if r else 0.0, mot.umbral if mot.umbral else 0.6)
        # Variabilidad cardiaca y su minigráfica
        l_vfc.setText(f'{mot.rmssd:.0f}' if mot.rmssd else '--')
        l_sdnn.setText(f'SDNN {mot.sdnn:.0f} ms' if mot.sdnn else 'SDNN --')
        if mot.hist:
            h = np.array(mot.hist); s = h[:, 0] > tn - 180
            c_vfc.setData(h[s, 0], h[s, 4], connect='finite')
        # Reloj de la sesión y punto de grabación que parpadea cada medio segundo.
        dur = grab.duracion()
        l_tiempo.setText(_reloj(dur))
        punto.setStyleSheet(f"background:{EMBS['morado60'] if int(dur * 2) % 2 == 0 else EMBS['gris80']};border-radius:4px")
        # Tabla de datos técnicos
        ri, nan = grab.reloj_ecg.info, float('nan')
        disp = getattr(a, 'nombre_disp', '') or ''
        vals['Archivo'].setText(os.path.basename(grab.ruta))
        vals['Audio'].setText(disp if len(disp) <= 28 else disp[:27] + '…')
        vals['Nivel de audio'].setText(f'{a.nivel_db:.0f} dBFS' + (f'   ({a.xruns} cortes)' if a.xruns else ''))
        vals['ECG'].setText(str(grab.fuente.estado))
        vals['Frecuencia real ECG'].setText(f"{ri.get('fs', nan):.2f} Hz   ({ri.get('deriva_ppm', nan):+.0f} ppm)" if ri else 'estimando')
        vals['Jitter BLE (p95)'].setText(f"{ri.get('jitter_p95_ms', nan):.1f} ms" if ri else 'estimando')
        vals['Muestras perdidas'].setText(str(grab.perdidas))
        vals['Umbral de γ'].setText(f'{mot.umbral:.2f}' if mot.umbral else '0.60 (inicial)')
        vals['Pitidos de sincronización'].setText(str(len(grab.sync_vivo)))
        vals['Último evento'].setText(ultimo['txt'])

    # Dos temporizadores: uno dibuja cada 50 ms y el otro hace los cálculos cada 250 ms
    timer = QtCore.QTimer(); timer.timeout.connect(redibujar); timer.start(50)
    tproc = QtCore.QTimer(); tproc.timeout.connect(mot.actualizar); tproc.start(250)
    if captura:
        # Captura de pantalla automática: después de `seg` segundos guarda la imagen y cierra la ventana
        seg, png = captura
        QtCore.QTimer.singleShot(int(seg * 1000), lambda: (win.grab().save(png), win.close()))
    win.show()
    app.exec()
    return mot
