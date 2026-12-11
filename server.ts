import 'dotenv/config';
import express from 'express';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const ttsAi = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  apiVersion: 'v1beta',
  httpOptions: {
    headers: {
      'User-Agent': 'aistudio-build',
    },
  },
});

type VoiceGender = 'male' | 'female';
type AgeGroup = '14' | '17' | '25' | '40' | '65';
type EmotionType = 'natural' | 'happy' | 'serious' | 'excited' | 'angry';

const EMOTION_MODIFIERS: Record<EmotionType, string> = {
  natural:
    'Natural expressive conversational Brazilian Portuguese emotion, warm lively intonation and clear vocal inflection.',
  happy:
    'Clearly cheerful, beaming, smiling voice with bright uplifted pitch, warm melodic phrasing, and unmistakable joyful energy.',
  serious:
    'Deep, serious, solemn and authoritative tone with steady lower-pitched emphasis, firm gravitas, and deliberate pacing.',
  excited:
    'Joyful, bright, cheerful and energetic Brazilian Portuguese delivery with enthusiastic warm melody, lively uplifted pitch, and vibrant emphasis.',
  angry:
    'Intense, angry, stern and forceful Brazilian Portuguese voice with sharp heated emphasis, tight tense cadence, and unmistakable anger.',
};

interface VoiceProfile {
  label: string;
  voiceName: 'Puck' | 'Zephyr' | 'Kore' | 'Fenrir' | 'Charon';
  style: string;
}

const VOICE_PROFILES: Record<AgeGroup, Record<VoiceGender, VoiceProfile>> = {
  '14': {
    male: {
      label: '14 anos · Garoto',
      voiceName: 'Puck',
      style:
        'Male voice. Speak in natural Brazilian Portuguese as a 14-year-old teenage boy: bright youthful male teen voice, slightly higher teenage pitch, casual lively cadence.',
    },
    female: {
      label: '14 anos · Garota',
      voiceName: 'Zephyr',
      style:
        'Female voice. Speak in natural Brazilian Portuguese as a 14-year-old teenage girl: bright youthful female teen voice, light expressive tone, natural teenage cadence.',
    },
  },
  '17': {
    male: {
      label: '17 anos · Jovem (Homem)',
      voiceName: 'Puck',
      style:
        'Male voice. Speak in natural Brazilian Portuguese as a 17-year-old young man: fresh adolescent-to-young-male voice, relaxed modern conversational rhythm, clear male resonance.',
    },
    female: {
      label: '17 anos · Jovem (Mulher)',
      voiceName: 'Zephyr',
      style:
        'Female voice. Speak in natural Brazilian Portuguese as a 17-year-old young woman: fresh expressive female youth voice, warm modern conversational tone.',
    },
  },
  '25': {
    male: {
      label: '25 anos · Jovem adulto',
      voiceName: 'Fenrir',
      style:
        'Male voice. Speak in natural Brazilian Portuguese as a 25-year-old young adult man: clear confident male voice, balanced chest resonance, warm contemporary cadence.',
    },
    female: {
      label: '25 anos · Jovem adulta',
      voiceName: 'Kore',
      style:
        'Female voice. Speak in natural Brazilian Portuguese as a 25-year-old young adult woman: warm poised articulate female voice, natural contemporary cadence.',
    },
  },
  '40': {
    male: {
      label: '40 anos · Adulto',
      voiceName: 'Fenrir',
      style:
        'Male voice. Speak in natural Brazilian Portuguese as a 40-year-old mature man: steady deep mid-low male chest resonance, calm confident grounded adult delivery.',
    },
    female: {
      label: '40 anos · Adulta',
      voiceName: 'Kore',
      style:
        'Female voice. Speak in natural Brazilian Portuguese as a 40-year-old mature woman: rich steady female chest resonance, calm assured articulate adult delivery.',
    },
  },
  '65': {
    male: {
      label: '65 anos · Idoso',
      voiceName: 'Charon',
      style:
        'Male voice. Speak in natural Brazilian Portuguese as a 65-year-old elderly man: deep seasoned slightly gravelly senior male voice, unhurried thoughtful warm phrasing.',
    },
    female: {
      label: '65 anos · Idosa',
      voiceName: 'Kore',
      style:
        'Female voice. Speak in natural Brazilian Portuguese as a 65-year-old elderly woman: warm seasoned gentle senior female voice, slightly softer slower thoughtful phrasing.',
    },
  },
};

const TTS_CACHE_MAX = 32;
const ttsCache = new Map<string, Buffer>();

function ensureWavHeader(buf: Buffer): Buffer {
  if (buf.length >= 12 && buf.subarray(0, 4).toString('ascii') === 'RIFF') {
    return buf;
  }
  const sampleRate = 24000;
  const numChannels = 1;
  const bitsPerSample = 16;
  const byteRate = (sampleRate * numChannels * bitsPerSample) / 8;
  const blockAlign = (numChannels * bitsPerSample) / 8;
  const header = Buffer.alloc(44);
  header.write('RIFF', 0, 'ascii');
  header.writeUInt32LE(36 + buf.length, 4);
  header.write('WAVE', 8, 'ascii');
  header.write('fmt ', 12, 'ascii');
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(numChannels, 22);
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(byteRate, 28);
  header.writeUInt16LE(blockAlign, 32);
  header.writeUInt16LE(bitsPerSample, 34);
  header.write('data', 36, 'ascii');
  header.writeUInt32LE(buf.length, 40);
  return Buffer.concat([header, buf]);
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  app.post('/api/tts', async (req, res) => {
    try {
      const text = typeof req.body?.text === 'string' ? req.body.text.trim() : '';
      const ageId = typeof req.body?.ageId === 'string' ? req.body.ageId : '25';
      const gender: VoiceGender = req.body?.gender === 'female' ? 'female' : 'male';
      const rawEmotion = typeof req.body?.emotion === 'string' ? req.body.emotion : 'natural';
      const emotion: EmotionType =
        rawEmotion in EMOTION_MODIFIERS ? (rawEmotion as EmotionType) : 'natural';
      const rawIntensity = Number(req.body?.emotionIntensity);
      const emotionIntensity = Number.isFinite(rawIntensity)
        ? Math.min(2.2, Math.max(0.5, rawIntensity))
        : 1.3;
      const intensityTier =
        emotionIntensity >= 1.6
          ? 'intense'
          : emotionIntensity >= 1.2
            ? 'expressive'
            : emotionIntensity < 0.85
              ? 'subtle'
              : 'normal';
      const intensityPrompt =
        intensityTier === 'intense'
          ? 'Strongly amplified vocal emotion with wide dynamic pitch range and vivid expressive emphasis.'
          : intensityTier === 'expressive'
            ? 'Richly expressive vocal delivery with generous pitch movement and clear emotional coloring.'
            : intensityTier === 'subtle'
              ? 'Gentle understated emotional coloring.'
              : '';

      if (!text) {
        res.status(400).json({ error: 'Digite um texto para o retrato falar.' });
        return;
      }

      if (text.length > 1200) {
        res.status(400).json({ error: 'O texto deve ter no máximo 1.200 caracteres.' });
        return;
      }

      const ageGroup = VOICE_PROFILES[ageId as AgeGroup];
      if (!ageGroup) {
        res.status(400).json({ error: 'Faixa etária de voz inválida.' });
        return;
      }
      const profile = ageGroup[gender];

      if (!process.env.GEMINI_API_KEY) {
        res.status(500).json({
          error: 'Chave GEMINI_API_KEY não configurada no painel Settings > Secrets.',
        });
        return;
      }

      const cacheKey = `${ageId}|${gender}|${emotion}|${intensityTier}|${text}`;
      const cachedWav = ttsCache.get(cacheKey);
      if (cachedWav) {
        res.setHeader('Content-Type', 'audio/wav');
        res.setHeader('Cache-Control', 'no-store');
        res.send(cachedWav);
        return;
      }

      const buildPayload = (model: string) => ({
        model,
        contents: [
          {
            role: 'user',
            parts: [
              {
                text,
                speechMetadata: {
                  style: [profile.style, EMOTION_MODIFIERS[emotion], intensityPrompt].filter(Boolean).join(' '),
                },
              },
            ],
          },
        ],
        config: {
          responseModalities: ['AUDIO'],
          speechConfig: {
            voiceConfig: {
              prebuiltVoiceConfig: {
                voiceName: profile.voiceName,
              },
            },
          },
        },
      });

      let response;
      try {
        response = await ttsAi.models.generateContent(buildPayload('gemini-3.8-flash-lite-tts'));
      } catch (liteErr: unknown) {
        const msg = liteErr instanceof Error ? liteErr.message : String(liteErr);
        const isQuota = msg.includes('429') || msg.includes('RESOURCE_EXHAUSTED');
        if (isQuota) {
          throw liteErr;
        }
        response = await ttsAi.models.generateContent(buildPayload('gemini-3.8-flash-tts'));
      }

      const base64Audio = response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
      if (!base64Audio) {
        res.status(502).json({ error: 'Não foi possível gerar o áudio da voz. Tente novamente.' });
        return;
      }

      const wavBuffer = ensureWavHeader(Buffer.from(base64Audio, 'base64'));
      if (ttsCache.size >= TTS_CACHE_MAX) {
        const oldestKey = ttsCache.keys().next().value;
        if (oldestKey) ttsCache.delete(oldestKey);
      }
      ttsCache.set(cacheKey, wavBuffer);

      res.setHeader('Content-Type', 'audio/wav');
      res.setHeader('Cache-Control', 'no-store');
      res.send(wavBuffer);
    } catch (err: unknown) {
      const rawMsg = err instanceof Error ? err.message : String(err);
      const isQuota = rawMsg.includes('429') || rawMsg.includes('RESOURCE_EXHAUSTED');
      if (isQuota) {
        console.warn('TTS quota limit reached (429).');
        res.status(429).json({
          error:
            'Limite de requisições de voz da API atingido no momento. Aguarde alguns instantes ou use um arquivo de áudio / microfone.',
        });
        return;
      }
      console.error('TTS error:', err);
      res.status(502).json({
        error: `Falha ao gerar fala: ${rawMsg || 'Erro inesperado ao sintetizar a voz.'}`,
      });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const port = Number(process.env.PORT) || 3000;
  app.listen(port, '0.0.0.0', () => {
    console.log(`FaceAnimate server running on http://0.0.0.0:${port}`);
  });
}

startServer();
