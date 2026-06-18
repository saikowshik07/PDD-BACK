/**
 * SignVision AI — Production Express Backend
 * Supabase primary DB with flat-file fallback when credentials are absent.
 */

const express = require('express');
const cors = require('cors');
const helmet = require('helmet');
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const bcrypt = require('bcryptjs');

const app = express();

// ---------------------------------------------------------------------------
// Environment loader
// ---------------------------------------------------------------------------
const envPath = path.join(__dirname, '../.env');
if (fs.existsSync(envPath)) {
    fs.readFileSync(envPath, 'utf-8').split(/\r?\n/).forEach(line => {
        const t = line.trim();
        if (!t || t.startsWith('#')) return;
        const eq = t.indexOf('=');
        if (eq === -1) return;
        const key = t.slice(0, eq).trim();
        let val = t.slice(eq + 1).trim();
        if ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'"))) val = val.slice(1, -1);
        if (!process.env[key]) process.env[key] = val;
    });
}

const PORT = process.env.PORT || 5000;
const JWT_SECRET = process.env.JWT_SECRET;
if (!JWT_SECRET || JWT_SECRET.length < 32) {
    throw new Error('[FATAL] JWT_SECRET env var required (min 32 chars)');
}

// ---------------------------------------------------------------------------
// Supabase (primary) — flat-file fallback when unconfigured
// ---------------------------------------------------------------------------
let supabase = null;
if (process.env.SUPABASE_URL && process.env.SUPABASE_SERVICE_ROLE_KEY) {
    try {
        const { createClient } = require('@supabase/supabase-js');
        supabase = createClient(process.env.SUPABASE_URL, process.env.SUPABASE_SERVICE_ROLE_KEY, {
            auth: { autoRefreshToken: false, persistSession: false }
        });
        console.log('[DB] Supabase connected:', process.env.SUPABASE_URL);
    } catch (e) {
        console.error('[DB] Supabase init failed:', e.message);
    }
} else {
    console.log('[DB] Supabase not configured — using flat-file fallback');
}

// Flat-file fallback
const DB_FILE = path.join(__dirname, '../database/db.json');
const defaultDB = { users: [], contacts: [], translations: [], emergencyLogs: [], progressLogs: [] };

function readDB() {
    try {
        if (!fs.existsSync(DB_FILE)) {
            const dir = path.dirname(DB_FILE);
            if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
            fs.writeFileSync(DB_FILE, JSON.stringify(defaultDB, null, 2), 'utf-8');
            return defaultDB;
        }
        return JSON.parse(fs.readFileSync(DB_FILE, 'utf-8'));
    } catch { return defaultDB; }
}

function writeDB(data) {
    try { fs.writeFileSync(DB_FILE, JSON.stringify(data, null, 2), 'utf-8'); } catch (e) { console.error('DB write error:', e); }
}

// ---------------------------------------------------------------------------
// Middleware
// ---------------------------------------------------------------------------
const allowedOrigins = process.env.ALLOWED_ORIGINS
    ? process.env.ALLOWED_ORIGINS.split(',').map(o => o.trim())
    : ['http://localhost:5173', 'http://localhost:5174'];

app.use(helmet());
app.use(cors({
    origin: (origin, cb) => {
        if (!origin || allowedOrigins.includes('*') || allowedOrigins.includes(origin)) cb(null, true);
        else cb(new Error('Origin not permitted'));
    },
    methods: ['GET', 'POST', 'PUT', 'DELETE', 'OPTIONS'],
    allowedHeaders: ['Content-Type', 'Authorization'],
    credentials: true
}));
app.use(express.json());

// Rate limiter — 120 req/min per IP
const rlStore = new Map();
app.use((req, res, next) => {
    const ip = req.ip || req.socket.remoteAddress;
    const now = Date.now();
    const win = 60000;
    if (!rlStore.has(ip)) rlStore.set(ip, []);
    const ts = rlStore.get(ip).filter(t => now - t < win);
    ts.push(now);
    rlStore.set(ip, ts);
    if (ts.length > 120) return res.status(429).json({ error: 'Too many requests' });
    next();
});

// ---------------------------------------------------------------------------
// JWT (custom HS256, no jsonwebtoken dep)
// ---------------------------------------------------------------------------
const jwtUtils = {
    sign(payload, secret) {
        const header = Buffer.from(JSON.stringify({ alg: 'HS256', typ: 'JWT' })).toString('base64url');
        const exp = Math.floor(Date.now() / 1000) + 7 * 24 * 60 * 60;
        const body = Buffer.from(JSON.stringify({ ...payload, exp })).toString('base64url');
        const sig = crypto.createHmac('sha256', secret).update(`${header}.${body}`).digest('base64url');
        return `${header}.${body}.${sig}`;
    },
    verify(token, secret) {
        const p = token.split('.');
        if (p.length !== 3) throw new Error('Invalid token');
        const sig = crypto.createHmac('sha256', secret).update(`${p[0]}.${p[1]}`).digest('base64url');
        if (sig !== p[2]) throw new Error('Invalid signature');
        const decoded = JSON.parse(Buffer.from(p[1], 'base64url').toString());
        if (decoded.exp && Math.floor(Date.now() / 1000) > decoded.exp) throw new Error('Token expired');
        return decoded;
    }
};

// Strip password from user objects before returning
function sanitizeUser(u) {
    if (!u) return u;
    const out = { ...u };
    delete out.password;
    delete out.password_hash;
    return out;
}

// ---------------------------------------------------------------------------
// Auth middleware
// ---------------------------------------------------------------------------
async function authenticate(req, res, next) {
    const authHeader = req.headers['authorization'];
    if (!authHeader) return res.status(401).json({ error: 'Access token required' });
    const token = authHeader.split(' ')[1];
    if (!token || token === 'undefined') return res.status(401).json({ error: 'Access token required' });
    try {
        const decoded = jwtUtils.verify(token, JWT_SECRET);
        let user;
        if (supabase) {
            const { data } = await supabase.from('users').select('*').eq('id', decoded.id).single();
            user = data;
        } else {
            const db = readDB();
            user = db.users.find(u => u.id === decoded.id);
        }
        if (!user) return res.status(401).json({ error: 'User not found' });
        req.user = user;
        next();
    } catch (e) {
        return res.status(401).json({ error: 'Access token required or expired' });
    }
}

// ==========================================================================
// PUBLIC ROUTES
// ==========================================================================

app.get('/api/health', (req, res) => {
    res.json({ status: 'ok', db: supabase ? 'supabase' : 'flatfile', uptime: process.uptime() });
});

app.post('/api/translations/translate', (req, res) => {
    const { text, targetLang } = req.body;
    if (!text || !targetLang) return res.status(400).json({ error: 'Missing text or targetLang' });
    const dict = {
        hi: { hello: 'नमस्ते', help: 'मदद', emergency: 'आपातकाल' },
        te: { hello: 'నమస్కారం', help: 'సహాయం', emergency: 'అత్యవసర పరిస్థితి' }
    };
    const word = text.toLowerCase().trim();
    const translated = (dict[targetLang] && dict[targetLang][word]) ? dict[targetLang][word] : text;
    res.json({ translatedText: translated });
});

// Register — direct email+password, no OTP
app.post('/api/auth/register', async (req, res) => {
    const { name, email, password, user_type } = req.body;
    if (!name || !email || !password) return res.status(400).json({ error: 'Name, email, and password are required' });
    if (!email.includes('@')) return res.status(400).json({ error: 'Invalid email address' });
    if (password.length < 8) return res.status(400).json({ error: 'Password must be at least 8 characters' });
    if (!/[A-Z]/.test(password)) return res.status(400).json({ error: 'Password must contain at least one uppercase letter' });
    if (!/[a-z]/.test(password)) return res.status(400).json({ error: 'Password must contain at least one lowercase letter' });
    if (!/[0-9]/.test(password)) return res.status(400).json({ error: 'Password must contain at least one number' });

    try {
        const passwordHash = bcrypt.hashSync(password, 10);
        const id = crypto.randomUUID ? crypto.randomUUID() : (crypto.randomBytes(16).toString('hex'));
        const emailLower = email.toLowerCase().trim();
        const now = new Date().toISOString();
        const newUser = {
            id,
            name: name.trim(),
            email: emailLower,
            password: passwordHash,
            user_type: user_type || 'public_user',
            xp_points: 0,
            learning_streak: 0,
            login_method: 'password',
            created_date: now,
            last_login: now,
            accessibility_settings: { large_text: false, high_contrast: false, voice_assistant: false }
        };

        if (supabase) {
            const { data: existing } = await supabase.from('users').select('id').eq('email', emailLower).maybeSingle();
            if (existing) return res.status(400).json({ error: 'Email address already registered' });
            const { data, error } = await supabase.from('users').insert(newUser).select().single();
            if (error) {
                if (error.code === '23505') return res.status(400).json({ error: 'Email address already registered' });
                return res.status(500).json({ error: 'Registration failed: ' + error.message });
            }
            const token = jwtUtils.sign({ id: data.id, email: data.email }, JWT_SECRET);
            return res.status(201).json({ message: 'Registration successful', token, user: sanitizeUser(data) });
        } else {
            const db = readDB();
            if (db.users.find(u => u.email === emailLower)) return res.status(400).json({ error: 'Email address already registered' });
            db.users.push(newUser);
            writeDB(db);
            const token = jwtUtils.sign({ id: newUser.id, email: newUser.email }, JWT_SECRET);
            return res.status(201).json({ message: 'Registration successful', token, user: sanitizeUser(newUser) });
        }
    } catch (e) {
        return res.status(500).json({ error: 'Registration failed: ' + e.message });
    }
});

// Login — email + password
app.post('/api/auth/login', async (req, res) => {
    const { email, password } = req.body;
    if (!email || !password) return res.status(400).json({ error: 'Email and password are required' });

    try {
        let user;
        const emailLower = email.toLowerCase().trim();

        if (supabase) {
            const { data, error } = await supabase.from('users').select('*').eq('email', emailLower).maybeSingle();
            if (error) return res.status(500).json({ error: 'Login failed: ' + error.message });
            user = data;
        } else {
            const db = readDB();
            user = db.users.find(u => u.email === emailLower);
        }

        if (!user) return res.status(401).json({ error: 'Invalid email or password' });
        const hash = user.password || user.password_hash;
        if (!hash || !bcrypt.compareSync(password, hash)) return res.status(401).json({ error: 'Invalid email or password' });

        if (supabase) {
            await supabase.from('users').update({ last_login: new Date().toISOString() }).eq('id', user.id);
        } else {
            const db = readDB();
            const idx = db.users.findIndex(u => u.id === user.id);
            if (idx !== -1) { db.users[idx].last_login = new Date().toISOString(); writeDB(db); }
        }

        const token = jwtUtils.sign({ id: user.id, email: user.email }, JWT_SECRET);
        return res.json({ message: 'Login successful', token, user: sanitizeUser(user) });
    } catch (e) {
        return res.status(500).json({ error: 'Login failed: ' + e.message });
    }
});

// ==========================================================================
// PRIVATE ROUTES
// ==========================================================================

app.get('/api/users/profile', authenticate, (req, res) => {
    res.json(sanitizeUser(req.user));
});

app.put('/api/users/settings', authenticate, async (req, res) => {
    const { name, user_type, xp_points, learning_streak, accessibility_settings } = req.body;
    const updates = {};
    if (name !== undefined) updates.name = name;
    if (user_type !== undefined) updates.user_type = user_type;
    if (xp_points !== undefined) updates.xp_points = xp_points;
    if (learning_streak !== undefined) updates.learning_streak = learning_streak;
    if (accessibility_settings !== undefined) updates.accessibility_settings = accessibility_settings;

    try {
        if (supabase) {
            const { data, error } = await supabase.from('users').update(updates).eq('id', req.user.id).select().single();
            if (error) return res.status(500).json({ error: error.message });
            return res.json({ message: 'Settings updated', user: sanitizeUser(data) });
        } else {
            const db = readDB();
            const idx = db.users.findIndex(u => u.id === req.user.id);
            if (idx === -1) return res.status(404).json({ error: 'User not found' });
            Object.assign(db.users[idx], updates);
            writeDB(db);
            return res.json({ message: 'Settings updated', user: sanitizeUser(db.users[idx]) });
        }
    } catch (e) { return res.status(500).json({ error: e.message }); }
});

app.get('/api/contacts', authenticate, async (req, res) => {
    try {
        if (supabase) {
            const { data, error } = await supabase.from('contacts').select('*').eq('user_id', req.user.id).order('created_at', { ascending: false });
            if (error) return res.status(500).json({ error: error.message });
            return res.json(data || []);
        } else {
            const db = readDB();
            return res.json(db.contacts.filter(c => c.user_id === req.user.id));
        }
    } catch (e) { return res.status(500).json({ error: e.message }); }
});

app.post('/api/contacts', authenticate, async (req, res) => {
    const { name, phone, category, priority } = req.body;
    if (!name || !phone || !category) return res.status(400).json({ error: 'Name, phone, and category are required' });
    const contact = { user_id: req.user.id, name, phone, category, priority: !!priority };
    try {
        if (supabase) {
            const { data, error } = await supabase.from('contacts').insert(contact).select().single();
            if (error) return res.status(500).json({ error: error.message });
            return res.status(201).json(data);
        } else {
            const db = readDB();
            const c = { id: Date.now(), ...contact };
            db.contacts.push(c);
            writeDB(db);
            return res.status(201).json(c);
        }
    } catch (e) { return res.status(500).json({ error: e.message }); }
});

app.put('/api/contacts/:id', authenticate, async (req, res) => {
    const { name, phone, category, priority } = req.body;
    const updates = {};
    if (name !== undefined) updates.name = name;
    if (phone !== undefined) updates.phone = phone;
    if (category !== undefined) updates.category = category;
    if (priority !== undefined) updates.priority = !!priority;
    try {
        if (supabase) {
            const { data, error } = await supabase.from('contacts').update(updates).eq('id', req.params.id).eq('user_id', req.user.id).select().single();
            if (error) return res.status(500).json({ error: error.message });
            if (!data) return res.status(404).json({ error: 'Contact not found' });
            return res.json(data);
        } else {
            const db = readDB();
            const idx = db.contacts.findIndex(c => String(c.id) === req.params.id && c.user_id === req.user.id);
            if (idx === -1) return res.status(404).json({ error: 'Contact not found' });
            Object.assign(db.contacts[idx], updates);
            writeDB(db);
            return res.json(db.contacts[idx]);
        }
    } catch (e) { return res.status(500).json({ error: e.message }); }
});

app.delete('/api/contacts/:id', authenticate, async (req, res) => {
    try {
        if (supabase) {
            const { error } = await supabase.from('contacts').delete().eq('id', req.params.id).eq('user_id', req.user.id);
            if (error) return res.status(500).json({ error: error.message });
            return res.json({ message: 'Contact deleted' });
        } else {
            const db = readDB();
            const before = db.contacts.length;
            db.contacts = db.contacts.filter(c => !(String(c.id) === req.params.id && c.user_id === req.user.id));
            if (db.contacts.length === before) return res.status(404).json({ error: 'Contact not found' });
            writeDB(db);
            return res.json({ message: 'Contact deleted' });
        }
    } catch (e) { return res.status(500).json({ error: e.message }); }
});

app.post('/api/translations', authenticate, async (req, res) => {
    const { source_type, source_content, translated_content, confidence } = req.body;
    if (!source_type || !source_content || !translated_content) return res.status(400).json({ error: 'Missing required fields' });
    const record = { user_id: req.user.id, source_type, source_content, translated_content, confidence: confidence || 100.0 };
    try {
        if (supabase) {
            const { data, error } = await supabase.from('translations').insert(record).select().single();
            if (error) return res.status(500).json({ error: error.message });
            return res.status(201).json(data);
        } else {
            const db = readDB();
            const t = { id: crypto.randomBytes(8).toString('hex'), ...record, created_at: new Date().toISOString() };
            db.translations.unshift(t);
            writeDB(db);
            return res.status(201).json(t);
        }
    } catch (e) { return res.status(500).json({ error: e.message }); }
});

app.get('/api/translations/history', authenticate, async (req, res) => {
    try {
        if (supabase) {
            const { data, error } = await supabase.from('translations').select('*').eq('user_id', req.user.id).order('created_at', { ascending: false });
            if (error) return res.status(500).json({ error: error.message });
            return res.json(data || []);
        } else {
            const db = readDB();
            return res.json(db.translations.filter(t => t.user_id === req.user.id));
        }
    } catch (e) { return res.status(500).json({ error: e.message }); }
});

app.post('/api/learning/progress', authenticate, async (req, res) => {
    const { category, lesson_name, xp_earned, accuracy_score } = req.body;
    const xp = xp_earned || 10;
    const progress = { user_id: req.user.id, category, lesson_name, xp_earned: xp, accuracy_score: accuracy_score || 80.0 };
    try {
        if (supabase) {
            const { data, error } = await supabase.from('progress_logs').insert(progress).select().single();
            if (error) return res.status(500).json({ error: error.message });
            await supabase.from('users').update({
                xp_points: (req.user.xp_points || 0) + xp,
                learning_streak: (req.user.learning_streak || 0) + 1
            }).eq('id', req.user.id);
            return res.status(201).json({ progress: data });
        } else {
            const db = readDB();
            const p = { id: crypto.randomBytes(8).toString('hex'), ...progress, completed_at: new Date().toISOString() };
            db.progressLogs.push(p);
            const uIdx = db.users.findIndex(u => u.id === req.user.id);
            if (uIdx !== -1) {
                db.users[uIdx].xp_points = (db.users[uIdx].xp_points || 0) + xp;
                db.users[uIdx].learning_streak = (db.users[uIdx].learning_streak || 0) + 1;
            }
            writeDB(db);
            return res.status(201).json({ progress: p });
        }
    } catch (e) { return res.status(500).json({ error: e.message }); }
});

app.post('/api/emergency/sos', authenticate, async (req, res) => {
    const { phrase_used, location } = req.body;
    const alert = { user_id: req.user.id, phrase_used, location: location || null, audio_played: true };
    try {
        if (supabase) {
            const { data, error } = await supabase.from('emergency_logs').insert(alert).select().single();
            if (error) return res.status(500).json({ error: error.message });
            return res.status(201).json({ status: 'ALERT_SENT', data });
        } else {
            const db = readDB();
            const a = { id: crypto.randomBytes(8).toString('hex'), ...alert, created_at: new Date().toISOString() };
            db.emergencyLogs.push(a);
            writeDB(db);
            return res.status(201).json({ status: 'ALERT_SENT', data: a });
        }
    } catch (e) { return res.status(500).json({ error: e.message }); }
});

app.use((req, res) => {
    res.status(404).json({ error: `Route not found: ${req.method} ${req.path}` });
});

app.listen(PORT, () => {
    console.log(`SignVision AI backend running on port ${PORT}`);
    console.log(`DB mode: ${supabase ? 'Supabase' : 'flat-file fallback'}`);
});
