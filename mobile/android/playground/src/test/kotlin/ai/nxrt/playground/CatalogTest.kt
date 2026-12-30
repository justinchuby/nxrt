package ai.nxrt.playground

import ai.nxrt.Tensor
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class CatalogTest {
    @Test fun feedbackUsesLogicalNames() {
        val call = Catalog.nanoDecoder
        val state = call.initialState()
        assertEquals(16, state.size)
        assertArrayEquals(longArrayOf(1, 4, 0, 128), state.getValue("cache0").shape)
        assertArrayEquals(longArrayOf(1, 8, 0, 128), state.getValue("cache2").shape)
        assertEquals("past_key_values.0.encoder.key", call.inputPorts["cache2"])
        assertEquals("present.0.encoder.key", call.outputPorts["cache2"])
        assertEquals(116, Catalog.starlingEncoder.initialState().size)
        assertArrayEquals(longArrayOf(1, 16, 0, 4), Catalog.tiny.initialState().getValue("cache0").shape)
    }

    @Test fun dimensionsMustAgree() {
        val binding = Binding("pixels", "input", 1, longArrayOf(1, -1, -1))
        val symbols = mutableMapOf<Long, Long>()
        binding.checked(Tensor.floats(longArrayOf(1, 2, 2), FloatArray(4)), symbols)
        assertThrows(IllegalArgumentException::class.java) {
            binding.checked(Tensor.floats(longArrayOf(1, 2, 1), FloatArray(2)), symbols)
        }
        assertThrows(IllegalArgumentException::class.java) { binding.checked(null, symbols) }
    }
}
