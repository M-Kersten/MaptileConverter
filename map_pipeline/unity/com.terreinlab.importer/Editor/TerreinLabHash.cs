using System;

namespace TerreinLab.Importing
{
    /// <summary>
    /// Random numbers that depend on a place and nothing else, so a tree keeps its species and a
    /// tuft of grass its spot every time an area is rebuilt.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <see cref="System.Random"/> and <see cref="UnityEngine.Random"/> give a sequence: the tenth
    /// tree's species would depend on the nine read before it, so one tree more or less in
    /// <c>trees.json</c>, or a different radius, would reshuffle every tree after it.
    /// <see cref="string.GetHashCode()"/> changes from one run of the editor to the next. A
    /// SplitMix64 stream seeded from the position itself has neither problem, and the same
    /// numbers come out on every machine and every Unity version.
    /// </para>
    /// <para>
    /// A position is rounded to the centimetre before it is hashed, so the last digit of a
    /// coordinate written by a different build of the pipeline does not change the outcome.
    /// </para>
    /// <para>
    /// This is a mutable struct: keep it in a local variable and draw from that.
    /// </para>
    /// </remarks>
    internal struct TerreinLabHash
    {
        const ulong Golden = 0x9E3779B97F4A7C15UL;

        ulong state;

        /// <summary>A stream that starts from a seed.</summary>
        /// <param name="seed">Any number.</param>
        public TerreinLabHash(ulong seed)
        {
            state = seed;
        }

        /// <summary>A stream for an RD position, rounded to the centimetre.</summary>
        /// <param name="rdX">RD easting in metres.</param>
        /// <param name="rdY">RD northing in metres.</param>
        /// <param name="salt">Different for each use, so two tools do not draw the same numbers at one spot.</param>
        public static TerreinLabHash AtRd(double rdX, double rdY, ulong salt)
        {
            return AtCell((long)Math.Round(rdX * 100.0), (long)Math.Round(rdY * 100.0), salt);
        }

        /// <summary>A stream for a cell of a grid.</summary>
        /// <param name="column">The column, counted from anywhere fixed.</param>
        /// <param name="row">The row, counted from anywhere fixed.</param>
        /// <param name="salt">Different for each use and each grid.</param>
        public static TerreinLabHash AtCell(long column, long row, ulong salt)
        {
            ulong seed = Mix(salt ^ Golden);
            seed = Mix(seed ^ (ulong)column);
            seed = Mix((seed + Golden) ^ (ulong)row);
            return new TerreinLabHash(seed);
        }

        /// <summary>A fixed number for a name, the same on every machine (64-bit FNV-1a).</summary>
        /// <param name="text">Any text.</param>
        public static ulong Salt(string text)
        {
            ulong hash = 0xCBF29CE484222325UL;
            foreach (char c in text ?? string.Empty)
            {
                hash ^= c;
                hash *= 0x100000001B3UL;
            }
            return hash;
        }

        /// <summary>The next 64 random bits.</summary>
        public ulong NextBits()
        {
            state += Golden;
            return Mix(state);
        }

        /// <summary>The next number from 0 up to but not including 1.</summary>
        public double NextUnit()
        {
            // The top 53 bits: every double this can return is equally likely.
            return (NextBits() >> 11) * (1.0 / 9007199254740992.0);
        }

        /// <summary>The next number from <paramref name="min"/> up to <paramref name="max"/>.</summary>
        /// <param name="min">The smallest.</param>
        /// <param name="max">The largest.</param>
        public float NextRange(float min, float max)
        {
            return (float)(min + (max - min) * NextUnit());
        }

        /// <summary>The SplitMix64 finaliser: every input bit reaches every output bit.</summary>
        /// <param name="z">Any number.</param>
        public static ulong Mix(ulong z)
        {
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            return z ^ (z >> 31);
        }
    }
}
