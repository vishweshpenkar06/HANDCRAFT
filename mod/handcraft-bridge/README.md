HandCraft Bridge

A client-side Fabric mod that applies HandCraft's gesture input INSIDE the game.

Why the mod rather than OS-level key injection:

  * No administrator rights and no UAC prompt.
  * No window-focus problem -- input is applied in the game process.
  * Precise camera control: yaw/pitch are applied in degrees, so look does not fight
    the player's real mouse the way relative OS mouse movement does.
  * The mod reports game state back to the engine, which is what makes context-aware
    gestures possible (pickaxe held, food held, GUI open).

Safety:

  * Listens on 127.0.0.1 ONLY. Non-loopback datagrams are dropped.
  * Dead-man switch: no valid packet for 250 ms releases every held input.
  * Out-of-order and replayed packets are dropped using the `seq` counter.
  * An unarmed engine cannot drive the game: `armed:false` is the default in every
    packet and the bridge refuses input unless it sees `armed:true`.
  * Press the emergency key (default F10) in-game to release everything and disarm.
  * Every external action is appended to `logs/handcraft-op.log`.

Multiplayer: automated input may violate the rules of public multiplayer servers.
Use this on singleplayer, LAN, or a server you own.

Standalone it does nothing -- it is a transport, not a controller.
