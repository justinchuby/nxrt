package ai.nxrt.playground

import ai.nxrt.Model
import ai.nxrt.Tensor
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Test

class WorkflowFormTest {
    @Test fun samplerPreview() {
        for (tensor in listOf(
            Tensor.floats(longArrayOf(2), floatArrayOf(0f, 1f)),
            Tensor.floats(longArrayOf(1, 1), floatArrayOf(Float.NaN)),
            Tensor.floats(longArrayOf(1, 1, 1), floatArrayOf(1.1f)),
            Tensor.floats(longArrayOf(1, 1, 1, 1), floatArrayOf(0f)),
            Tensor(6, longArrayOf(1, 1), ByteArray(4)),
            Tensor(1, longArrayOf(Long.MAX_VALUE, 2), byteArrayOf()),
            Tensor.floats(longArrayOf(1001, 1000), FloatArray(1_001_000))
        )) assertNull(grayscaleValues(tensor))
        val values = floatArrayOf(0f, 0.5f, 1f)
        assertArrayEquals(values, grayscaleValues(Tensor.floats(longArrayOf(1, 3), values)), 0f)
    }

    private val batch = WorkflowForm.Axis("batch")
    private val dims = listOf(Model.Dimension.Symbol("batch"), Model.Dimension.Any)
    private val form = WorkflowForm(Model.TensorPorts(
        mapOf(
            "a" to Model.Port("int64", dims, true),
            "b" to Model.Port("float32", dims, true),
            "c" to Model.Port("bool", emptyList(), false),
        ),
        emptyMap(),
    ))

    @Test fun workflowInputs() {
        val width = WorkflowForm.Axis("b", 1)
        assertEquals(listOf(batch, WorkflowForm.Axis("a", 1), width), form.axes)
        val inputs = form.feeds(mapOf("a" to "1,2"), mapOf(batch to "2", width to "3"))
        assertArrayEquals(longArrayOf(2, 1), inputs.getValue("a").shape)
        assertArrayEquals(longArrayOf(2, 3), inputs.getValue("b").shape)
        assertNull(inputs["c"])
        assertArrayEquals(byteArrayOf(1), form.feeds(mapOf("c" to "true"), emptyMap()).getValue("c").data)
    }

    @Test fun invalidInputs() {
        assertThrows(IllegalArgumentException::class.java) { form.feeds(mapOf("a" to "1,2"), emptyMap()) }
        assertThrows(IllegalArgumentException::class.java) { form.feeds(emptyMap(), mapOf(batch to "-2")) }
        assertThrows(IllegalArgumentException::class.java) { form.feeds(emptyMap(), mapOf(batch to "500001")) }
    }
}
