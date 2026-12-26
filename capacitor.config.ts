/**
 * Configuración de Capacitor lista para empaquetar KiraSekai como APK de Android.
 * Usa la carpeta compilada `dist/` generada por `npm run build` con soporte offline
 * y acceso libre a internet para descargar voces neurales, Qwen2.5 y Whisper locales.
 */
const config = {
  appId: 'com.kirasekai.companion',
  appName: 'KiraSekai',
  webDir: 'dist',
  backgroundColor: '#0E0D14',
  server: {
    androidScheme: 'https',
    cleartext: true,
    allowNavigation: [
      'huggingface.co',
      '*.huggingface.co',
      '*.hf.co',
      'cdn.jsdelivr.net',
      'cdnjs.cloudflare.com',
      'fonts.googleapis.com',
      'fonts.gstatic.com',
    ],
  },
  android: {
    allowMixedContent: true,
    captureInput: true,
    webContentsDebuggingEnabled: false,
    backgroundColor: '#0E0D14',
  },
};

export default config;
