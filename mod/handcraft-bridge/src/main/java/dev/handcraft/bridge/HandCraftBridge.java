package dev.handcraft.bridge;

import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientLifecycleEvents;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.rendering.v1.HudRenderCallback;
import net.minecraft.client.Minecraft;

/**
 * Client entrypoint.
 *
 * <p>Applies the engine's packets on the client thread once per tick, sends game state
 * back, and owns the in-game ACTIVE/IDLE indicator.
 *
 * <p>Every 1.21.8 name used here was read out of the official Mojang mappings for that
 * version rather than recalled -- {@code Minecraft}, {@code Options}, {@code KeyMapping},
 * {@code MultiPlayerGameMode}, {@code keyUp}/{@code keyDown}/{@code keyLeft}/
 * {@code keyRight}, {@code GuiGraphics}. Yarn's only 1.21.8 build is flagged unstable,
 * which is why the project uses official mappings (DECISIONS.md D13).
 */
public final class HandCraftBridge implements ClientModInitializer {

    private static final int DEFAULT_ENGINE_PORT = 47800;
    private static final int DEFAULT_STATE_PORT = 47801;
    private static final long DEFAULT_DEADMAN_MS = 250L;
    private static final String EMERGENCY_KEY = "keySprint"; // rebound below if configurable

    private BridgeReceiver receiver;
    private StateSender sender;
    private InputApplier applier;
    private long lastTickNs;

    @Override
    public void onInitializeClient() {
        int enginePort = Integer.getInteger("handcraft.enginePort", DEFAULT_ENGINE_PORT);
        int statePort = Integer.getInteger("handcraft.statePort", DEFAULT_STATE_PORT);
        long deadmanMs = Long.getLong("handcraft.deadmanMs", DEFAULT_DEADMAN_MS);
        String bind = System.getProperty("handcraft.bind", "127.0.0.1");

        try {
            receiver = new BridgeReceiver(bind, enginePort, deadmanMs);
            receiver.start();
        } catch (RuntimeException e) {
            System.err.println("[HandCraft] " + e.getMessage() + " -- bridge disabled");
            return;
        }

        sender = new StateSender(bind, statePort);
        applier = new InputApplier();

        ClientTickEvents.END_CLIENT_TICK.register(this::onTick);
        ClientLifecycleEvents.CLIENT_STOPPING.register(this::onStop);
        HudRenderCallback.EVENT.register(this::onHudRender);

        System.out.println("[HandCraft] bridge listening on " + bind + ":" + enginePort
                + " (dead-man " + deadmanMs + "ms)");
    }

    private void onTick(Minecraft mc) {
        lastTickNs = System.nanoTime();

        // The receiver thread never touches Minecraft state; everything game-facing runs
        // here, on the client thread, where it belongs.
        BridgeReceiver.Packet packet = receiver.latest();
        applier.apply(mc, packet, receiver.isEngineAlive());

        if (mc.player != null && sender != null) {
            sender.send(mc, packet);
        }
    }

    private void onHudRender(net.minecraft.client.gui.GuiGraphics graphics,
                             net.minecraft.client.RenderTickCounter tickCounter) {
        Minecraft mc = Minecraft.getInstance();
        if (mc.options.renderDebug) {
            return; // do not fight the F3 screen
        }
        boolean armed = applier.isArmed();
        boolean alive = receiver != null && receiver.isEngineAlive();

        String label = !alive ? "HandCraft: NO ENGINE"
                : applier.isEstopped() ? "HandCraft: STOPPED"
                : armed ? "HandCraft: ACTIVE"
                : "HandCraft: IDLE";

        int colour = !alive ? 0xFF5555 : applier.isEstopped() ? 0xFFAA00 : armed ? 0x55FF55 : 0xFFFFFF;

        // drawString is (String, x, y, colour, dropShadow) in 1.21.x.
        graphics.drawString(mc.font, label, 4, 4, colour, true);
    }

    private void onStop(Minecraft mc) {
        // Best-effort release so a quit can never leave the player sprinting into a wall.
        if (applier != null) {
            applier.releaseAll();
        }
        if (receiver != null) {
            receiver.shutdown();
        }
        if (sender != null) {
            sender.close();
        }
    }

    public static String emergencyKeyName() {
        return EMERGENCY_KEY;
    }
}
