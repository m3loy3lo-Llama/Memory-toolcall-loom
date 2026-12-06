import { spawn, exec } from 'child_process';
import path from 'path';
import { fileURLToPath } from 'url';
import util from 'util';
import fs from 'fs';

const execPromise = util.promisify(exec);

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export function getDiffusionPythonPath() {
    if (process.env.DIFFUSION_PYTHON_PATH) {
        return process.env.DIFFUSION_PYTHON_PATH;
    }
    const localVenv = path.join(__dirname, '.venv', 'bin', 'python');
    if (fs.existsSync(localVenv)) {
        return localVenv;
    }
    const parentVenv = path.join(__dirname, '..', '.venv', 'bin', 'python');
    if (fs.existsSync(parentVenv)) {
        return parentVenv;
    }
    return 'python3';
}

const PYTHON_PATH = getDiffusionPythonPath();
const SCRIPT_PATH = path.join(__dirname, 'local_diffusion.py');
const PORT = 3002;
const SERVER_URL = `http://127.0.0.1:${PORT}`;

// DEVICE CONFIGURATION:
// Set to 'auto' or 'mps' by default
const FORCED_DEVICE = process.env.DIFFUSION_DEVICE || 'mps'; 

async function killProcessOnPort(port) {
    try {
        const { stdout } = await execPromise(`lsof -t -i:${port}`);
        const pid = stdout.trim();
        if (pid) {
            console.log(`⚠️ Port ${port} is in use by PID ${pid}. Terminating process...`);
            await execPromise(`kill -9 ${pid}`);
            // Wait 1.5 seconds for port release
            await new Promise(resolve => setTimeout(resolve, 1500));
        }
    } catch (err) {
        // lsof returns exit code 1 if no process is found on the port
        if (err.code !== 1) {
            console.warn(`⚠️ Warning checking port ${port}:`, err.message);
        }
    }
}

class LocalDiffusionService {
    constructor() {
        this.process = null;
        this.isInitialized = false;
    }

    /**
     * Initialize the local diffusion server process.
     */
    async initialize() {
        if (this.isInitialized) {
            if (!this.process || this.process.killed) {
                console.warn('⚠️ Local Diffusion process lost - reinitializing...');
                this.isInitialized = false;
            } else {
                console.log('✅ Local Diffusion server persists');
                return;
            }
        }

        console.log('🎨 INITIALIZING LOCAL DIFFUSION ORACLE DEAMON');
        
        // Clean up any stale process occupying the port first
        await killProcessOnPort(PORT);

        try {
            console.log(`🚀 Spawning local_diffusion server on port ${PORT} with device ${FORCED_DEVICE}...`);
            
            const args = [
                SCRIPT_PATH, 
                '--server', 
                '--port', PORT.toString(),
                '--device', FORCED_DEVICE
            ];

            // Run Python with PYTHONUNBUFFERED=1 to ensure we get logs instantly
            this.process = spawn(PYTHON_PATH, args, {
                stdio: ['pipe', 'pipe', 'pipe'],
                detached: false,
                env: {
                    ...process.env,
                    PYTHONUNBUFFERED: '1'
                }
            });

            this.process.stdout.on('data', (data) => {
                const text = data.toString().trim();
                if (text) {
                    console.log(`🎨 Diffusion out: ${text}`);
                }
            });

            this.process.stderr.on('data', (data) => {
                const text = data.toString().trim();
                if (text) {
                    console.error(`🎨 Diffusion err: ${text}`);
                }
            });

            this.process.on('error', (err) => {
                console.error('❌ Diffusion process error:', err);
                this.isInitialized = false;
            });

            this.process.on('exit', (code, signal) => {
                console.warn(`⚠️ Diffusion process exited with code ${code}, signal ${signal}`);
                this.isInitialized = false;
            });

            // Register cleanup handlers
            this.registerCleanupHandlers();

            // Wait for server to load the model and listen
            await this.waitForServerReady();

            this.isInitialized = true;
            console.log('✨ LOCAL DIFFUSION SERVICE ACTIVATED AND WARMED');

        } catch (error) {
            console.error(`❌ LOCAL DIFFUSION SERVICE FAILURE: ${error.message}`);
            this.cleanup();
            throw error;
        }
    }

    /**
     * Poll the python HTTP server's health check route until it returns 200 OK.
     */
    async waitForServerReady(retries = 40) {
        console.log('⏳ Waiting for local diffusion server weights to load...');
        for (let i = 0; i < retries; i++) {
            try {
                const response = await fetch(`${SERVER_URL}/health`, {
                    method: 'GET',
                    signal: AbortSignal.timeout(1000)
                });
                if (response.ok) {
                    console.log('✅ Local Diffusion server ready (Health Checked)');
                    return;
                }
            } catch (err) {
                // Not ready yet
            }

            if ((i + 1) % 5 === 0) {
                console.log(`⏳ Loading weights and starting Python server... (${i + 1}/${retries})`);
            }
            await new Promise(resolve => setTimeout(resolve, 3000));
        }
        throw new Error('Local Diffusion server failed to start within timeout period');
    }

    /**
     * Send generation request to the local HTTP Python server.
     */
    async generateImage(prompt, outputPath) {
        if (!this.isInitialized) {
            console.warn('⚠️ Diffusion service not initialized yet. Trying to initialize...');
            await this.initialize();
        }

        console.log(`🎨 API: Sending generation request to local Python server: "${prompt}"`);
        
        try {
            const response = await fetch(`${SERVER_URL}/generate`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ prompt, output: outputPath })
            });

            if (!response.ok) {
                const errBody = await response.text();
                throw new Error(`Python server responded with status ${response.status}: ${errBody}`);
            }

            const result = await response.json();
            if (!result.success) {
                throw new Error(`Python generation failed: ${result.error}`);
            }

            return result;
        } catch (err) {
            console.error('❌ Error during local diffusion request:', err.message);
            throw err;
        }
    }

    /**
     * Kill the Python process if running.
     */
    cleanup() {
        if (this.process) {
            console.log('🧹 Cleaning up Local Diffusion background process...');
            try {
                this.process.kill();
            } catch (e) {
                // Ignore
            }
            this.process = null;
            this.isInitialized = false;
        }
    }

    registerCleanupHandlers() {
        // Ensure child process is killed on Node exit
        process.on('exit', () => {
            this.cleanup();
        });
    }
}

export const diffusionService = new LocalDiffusionService();
