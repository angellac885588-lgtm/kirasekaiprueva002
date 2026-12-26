import { execSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const root = process.cwd();
const distDir = path.join(root, 'dist');
const androidDir = path.join(root, 'android');
const mainDir = path.join(androidDir, 'app', 'src', 'main');
const manifestPath = path.join(mainDir, 'AndroidManifest.xml');
const xmlResDir = path.join(mainDir, 'res', 'xml');
const networkConfigPath = path.join(xmlResDir, 'network_security_config.xml');

if (!fs.existsSync(distDir) || !fs.existsSync(path.join(distDir, 'index.html'))) {
  console.error('No se encontró dist/index.html. Ejecuta primero: npm run build');
  process.exit(1);
}

const run = (cmd) => {
  console.log(`> ${cmd}`);
  execSync(cmd, { stdio: 'inherit', cwd: root });
};

if (!fs.existsSync(androidDir)) {
  run('npx cap add android');
}

run('npx cap sync android');

// 1. Write permissive network_security_config.xml so Android never blocks HTTPS/HTTP model downloads
fs.mkdirSync(xmlResDir, { recursive: true });
const networkSecurityXml = `<?xml version="1.0" encoding="utf-8"?>
<network-security-config>
    <base-config cleartextTrafficPermitted="true">
        <trust-anchors>
            <certificates src="system" />
            <certificates src="user" />
        </trust-anchors>
    </base-config>
    <domain-config cleartextTrafficPermitted="true">
        <domain includeSubdomains="true">huggingface.co</domain>
        <domain includeSubdomains="true">hf.co</domain>
        <domain includeSubdomains="true">cdn.jsdelivr.net</domain>
        <domain includeSubdomains="true">cdnjs.cloudflare.com</domain>
        <domain includeSubdomains="true">fonts.googleapis.com</domain>
        <domain includeSubdomains="true">fonts.gstatic.com</domain>
        <domain includeSubdomains="true">localhost</domain>
    </domain-config>
</network-security-config>
`;
fs.writeFileSync(networkConfigPath, networkSecurityXml, 'utf8');
console.log('Configuración de red abierta escrita en res/xml/network_security_config.xml');

// 2. Patch AndroidManifest.xml with network, audio, camera, sensors, ARCore optional, and largeHeap
if (fs.existsSync(manifestPath)) {
  let manifest = fs.readFileSync(manifestPath, 'utf8');
  let changed = false;

  const requiredPermissions = [
    'android.permission.INTERNET',
    'android.permission.ACCESS_NETWORK_STATE',
    'android.permission.ACCESS_WIFI_STATE',
    'android.permission.CAMERA',
    'android.permission.RECORD_AUDIO',
    'android.permission.MODIFY_AUDIO_SETTINGS',
    'android.permission.HIGH_SAMPLING_RATE_SENSORS',
    'android.permission.WAKE_LOCK',
  ];

  const missingPerms = requiredPermissions.filter((perm) => !manifest.includes(perm));
  if (missingPerms.length > 0) {
    const block = missingPerms
      .map((perm) => `    <uses-permission android:name="${perm}" />`)
      .join('\n');
    manifest = manifest.replace('<application', `${block}\n\n    <application`);
    changed = true;
    console.log(`Permisos añadidos en AndroidManifest.xml: ${missingPerms.length}`);
  } else {
    console.log('AndroidManifest.xml ya tenía todos los permisos necesarios.');
  }

  const optionalFeatures = [
    '    <uses-feature android:name="android.hardware.camera" android:required="false" />',
    '    <uses-feature android:name="android.hardware.camera.autofocus" android:required="false" />',
    '    <uses-feature android:name="android.hardware.camera.ar" android:required="false" />',
    '    <uses-feature android:name="android.hardware.microphone" android:required="false" />',
    '    <uses-feature android:name="android.hardware.sensor.accelerometer" android:required="false" />',
    '    <uses-feature android:name="android.hardware.sensor.gyroscope" android:required="false" />',
    '    <uses-feature android:glEsVersion="0x00030000" android:required="false" />',
  ];

  const missingFeatures = optionalFeatures.filter((line) => {
    const nameMatch = line.match(/android:name="([^"]+)"/);
    if (nameMatch) return !manifest.includes(`android:name="${nameMatch[1]}"`);
    return !manifest.includes('android:glEsVersion="0x00030000"');
  });
  if (missingFeatures.length > 0) {
    manifest = manifest.replace('<application', `${missingFeatures.join('\n')}\n\n    <application`);
    changed = true;
  }

  // Android 11+ package visibility for optional ARCore detection
  if (!manifest.includes('com.google.ar.core" />')) {
    if (manifest.includes('<queries>')) {
      manifest = manifest.replace(
        '<queries>',
        '<queries>\n        <package android:name="com.google.ar.core" />',
      );
    } else {
      manifest = manifest.replace(
        '<application',
        '    <queries>\n        <package android:name="com.google.ar.core" />\n    </queries>\n\n    <application',
      );
    }
    changed = true;
  }

  // Ensure <application> has largeHeap (prevents OOM with Qwen2.5 + VRM 3D), hardware acceleration & open network config
  const ensureAppAttr = (attrName, attrValue) => {
    if (!manifest.includes(`${attrName}=`)) {
      manifest = manifest.replace('<application', `<application\n        ${attrName}="${attrValue}"`);
      changed = true;
    } else {
      const regex = new RegExp(`${attrName}="[^"]*"`);
      const next = manifest.replace(regex, `${attrName}="${attrValue}"`);
      if (next !== manifest) {
        manifest = next;
        changed = true;
      }
    }
  };

  ensureAppAttr('android:usesCleartextTraffic', 'true');
  ensureAppAttr('android:networkSecurityConfig', '@xml/network_security_config');
  ensureAppAttr('android:largeHeap', 'true');
  ensureAppAttr('android:hardwareAccelerated', 'true');

  if (!manifest.includes('android:name="com.google.ar.core"')) {
    manifest = manifest.replace(
      '</application>',
      '        <meta-data android:name="com.google.ar.core" android:value="optional" />\n    </application>',
    );
    changed = true;
  }

  if (changed) {
    fs.writeFileSync(manifestPath, manifest, 'utf8');
    console.log('AndroidManifest.xml actualizado para red abierta, VR/AR y modelos locales.');
  }
}

// 3. Configure MainActivity WebView settings for audio/video playback, DOM storage & network compatibility
function findMainActivityJava(dir) {
  if (!fs.existsSync(dir)) return null;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      const found = findMainActivityJava(full);
      if (found) return found;
    } else if (entry.name === 'MainActivity.java') {
      return full;
    }
  }
  return null;
}

const mainActivityPath = findMainActivityJava(path.join(mainDir, 'java'));
if (mainActivityPath) {
  const src = fs.readFileSync(mainActivityPath, 'utf8');
  if (!src.includes('setMediaPlaybackRequiresUserGesture')) {
    const pkgMatch = src.match(/^package\s+([^;]+);/m);
    if (pkgMatch) {
      const pkg = pkgMatch[1];
      const enhancedJava = `package ${pkg};

import android.os.Bundle;
import android.webkit.WebSettings;
import android.webkit.WebView;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        if (this.bridge != null && this.bridge.getWebView() != null) {
            WebView webView = this.bridge.getWebView();
            WebSettings settings = webView.getSettings();
            settings.setJavaScriptEnabled(true);
            settings.setDomStorageEnabled(true);
            settings.setDatabaseEnabled(true);
            settings.setMediaPlaybackRequiresUserGesture(false);
            settings.setMixedContentMode(WebSettings.MIXED_CONTENT_COMPATIBILITY_MODE);
            settings.setCacheMode(WebSettings.LOAD_DEFAULT);
            settings.setJavaScriptCanOpenWindowsAutomatically(true);
        }
    }
}
`;
      fs.writeFileSync(mainActivityPath, enhancedJava, 'utf8');
      console.log('MainActivity.java optimizado para audio/voz, cámara AR y almacenamiento local.');
    }
  } else {
    console.log('MainActivity.java ya estaba optimizado.');
  }
}

const gradlewPath = path.join(androidDir, 'gradlew');
if (fs.existsSync(gradlewPath) && process.platform !== 'win32') {
  fs.chmodSync(gradlewPath, 0o755);
}

console.log('\nProyecto Android listo en ./android');
console.log('Siguiente paso:');
console.log('- Con Android Studio: npx cap open android');
console.log('- Por terminal (APK debug): cd android && ./gradlew assembleDebug');
console.log('El archivo APK quedará en: android/app/build/outputs/apk/debug/app-debug.apk');
